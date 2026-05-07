/*
 * SASS-Bench Extractor: NVBit tool for ground truth extraction.
 *
 * Outputs JSON-lines:
 *   - {"type":"sass_listing", ...}   — full SASS disassembly at kernel launch
 *   - {"type":"reg_state", ...}      — probed register values at specified points
 *
 * Probe points are specified via PROBE_SPEC environment variable:
 *   PROBE_SPEC="after:12:R3,after:14:R3,before:16:R0"
 *   Format: <before|after>:<instr_idx>:<reg_name>[,...]
 *
 * If PROBE_SPEC is empty, probes all instructions' full register file (AFTER only).
 *
 * Other environment variables:
 *   TARGET_CTA_X/Y/Z  — filter to specific CTA (-1 = all)
 *   TARGET_WARP        — filter to specific warp (-1 = all)
 *   TOOL_VERBOSE       — enable verbose logging to stderr
 *   OUTPUT_FILE        — output file for JSON (default: stdout)
 */

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "nvbit_tool.h"
#include "nvbit.h"

#define USE_ASYNC_STREAM
#include "utils/channel.hpp"

#include "common.h"
#include "json_writer.h"

/* ── Channel ── Per [[WI-2026-03-30-003]]: configurable via CHANNEL_SIZE_MB */
#define CHANNEL_SIZE_DEFAULT (8l << 20) /* 8 MB */
static long channel_size = CHANNEL_SIZE_DEFAULT;
static __managed__ ChannelDev channel_dev;
static ChannelHost channel_host;
static uint64_t total_records = 0; /* record counter for diagnostics */

/* Per [[WI-2026-03-31-003]]: iteration counter buffer.
 * Layout: num_probes slices of MAX_CTA_WARPS int32 counters each.
 * Host pre-computes per-probe base pointer so device needs only 1 extra arg. */
static int32_t *d_iter_counters = nullptr;
#define MAX_CTA_WARPS 4096    /* 128 CTAs * 32 warps — generous upper bound */
#define MAX_PROBES    256
#define ITER_BUF_SIZE (MAX_CTA_WARPS * MAX_PROBES) /* total int32 entries */

/* ── Thread control ── */
pthread_t recv_thread;
enum class RecvState { WORKING, STOP, FINISHED };
volatile RecvState recv_state = RecvState::STOP;
pthread_mutex_t cuda_event_mutex;
/* Protects writes to `out` from both the receiver thread and the main thread.
 * Required because output_buffer records are written in is_exit (main thread)
 * while the receiver thread may still be writing reg_state records. */
pthread_mutex_t out_mutex = PTHREAD_MUTEX_INITIALIZER;
bool skip_callback_flag = false;

/* ── Configuration ── */
int32_t target_cta_x = -1, target_cta_y = -1, target_cta_z = -1;
int32_t target_warp = -1;
int verbose = 0;
std::string output_file;
std::string probe_spec;
FILE *out = stdout;
jw_t jw;

/* ── Probe point definition ── */

struct ProbePoint {
    int instr_idx;
    ipoint_t point;         /* IPOINT_BEFORE or IPOINT_AFTER */
    RecordType rec_type;
    std::vector<int> reg_nums;
};

std::vector<ProbePoint> probe_points;

/* Map from (instr_idx, rec_type) to probe point index — for receiver thread */
struct ProbeKey {
    int instr_idx;
    int rec_type;
    bool operator<(const ProbeKey &o) const {
        if (instr_idx != o.instr_idx) return instr_idx < o.instr_idx;
        return rec_type < o.rec_type;
    }
};
std::map<ProbeKey, int> probe_map;

/* Per [[WI-2026-03-30-002]]: memory probe points — separate from register probes */
struct MemProbePoint {
    int instr_idx;
    ipoint_t point;     /* IPOINT_BEFORE (store) or IPOINT_AFTER (load) */
    int reg_num;        /* data register to capture alongside address */
    int mem_space;      /* MemorySpace enum, filled at instrumentation time */
    bool is_store;
};
std::vector<MemProbePoint> mem_probe_points;

/* Instruction SASS strings for receiver output */
std::map<int, std::string> instr_sass_map;

std::unordered_set<CUfunction> already_instrumented;

/* ── Output buffer capture ── Per [[RFC-0001:C-OUTPUT-CAPTURE]] */

struct OutputSpec {
    std::string name;   /* matches expected_outputs.arrays key */
    int arg_idx;        /* 0-based kernel argument index */
    int n;              /* number of logical elements */
    int bits;           /* bits per logical element: 4, 8, 16, 32, or 64 */
};
std::vector<OutputSpec> output_specs;
std::string dump_outputs_spec;

/* Per [[RFC-0001:C-OUTPUT-CAPTURE]]: track device pointers for output args
 * so they can be matched when the kernel binary does cuMemcpyDtoH. */
struct PendingOutput {
    OutputSpec spec;
    CUdeviceptr dev_ptr;   /* device pointer seen at kernel launch */
    bool captured;
};
std::vector<PendingOutput> pending_outputs;  /* reset per kernel launch */

/* Fallback: captured buffers from our own cudaMemcpy (kernel launch is_exit),
 * used when the kernel binary doesn't do a standard DtoH copy. */
struct CapturedBuffer {
    OutputSpec spec;
    std::vector<uint8_t> data;
};
std::vector<CapturedBuffer> captured_buffers;

static void parse_dump_outputs(const std::string &spec) {
    if (spec.empty()) return;
    std::istringstream ss(spec);
    std::string token;
    while (std::getline(ss, token, ',')) {
        char name[64] = {};
        int arg_idx = -1, n = -1, bits = -1;
        int nf = sscanf(token.c_str(), "%63[^:]:%d:%d:%d", name, &arg_idx, &n, &bits);
        if (nf < 4 || arg_idx < 0 || n <= 0 ||
            (bits != 4 && bits != 8 && bits != 16 && bits != 32 && bits != 64)) {
            fprintf(stderr, "WARNING: invalid DUMP_OUTPUTS token '%s' "
                    "(bits must be 4/8/16/32/64)\n", token.c_str());
            continue;
        }
        output_specs.push_back({name, arg_idx, n, bits});
        if (verbose) {
            fprintf(stderr, "[ext] output capture: name=%s arg_idx=%d n=%d bits=%d\n",
                    name, arg_idx, n, bits);
        }
    }
}

/* ── Parse probe spec ── */

static int parse_reg_name(const char *name) {
    /* R0..R255 — general-purpose registers */
    if (name[0] == 'R' && name[1] >= '0' && name[1] <= '9') {
        return atoi(name + 1);
    }
    /* Per [[WI-2026-03-30-001]]: UR0..UR63 — uniform registers.
     * Encoded with REG_FLAG_UNIFORM so device/host code can distinguish. */
    if (name[0] == 'U' && name[1] == 'R' && name[2] >= '0' && name[2] <= '9') {
        int n = atoi(name + 2);
        if (n < 0 || n > 63) return -1;
        return n | REG_FLAG_UNIFORM;
    }
    return -1;
}

static void parse_probe_spec(const std::string &spec) {
    if (spec.empty()) return;

    std::istringstream ss(spec);
    std::string token;
    while (std::getline(ss, token, ',')) {
        /* Format: before|after:instr_idx:RegName */
        char point_str[16] = {};
        int instr_idx = -1;
        char reg_str[16] = {};

        int nfields = sscanf(token.c_str(), "%15[^:]:%d:%15[^:]",
                             point_str, &instr_idx, reg_str);
        if (nfields < 3) {
            fprintf(stderr, "WARNING: invalid probe spec token '%s'\n", token.c_str());
            continue;
        }

        /* Per [[WI-2026-03-30-002]]: mem_before/mem_after for memory probes */
        bool is_mem_probe = false;
        ipoint_t ipoint;
        RecordType rec_type;
        if (strcmp(point_str, "before") == 0) {
            ipoint = IPOINT_BEFORE;
            rec_type = REC_BEFORE;
        } else if (strcmp(point_str, "after") == 0) {
            ipoint = IPOINT_AFTER;
            rec_type = REC_AFTER;
        } else if (strcmp(point_str, "mem_before") == 0) {
            ipoint = IPOINT_BEFORE;
            rec_type = REC_MEM;
            is_mem_probe = true;
        } else if (strcmp(point_str, "mem_after") == 0) {
            ipoint = IPOINT_AFTER;
            rec_type = REC_MEM;
            is_mem_probe = true;
        } else {
            fprintf(stderr, "WARNING: invalid point '%s' in probe spec\n", point_str);
            continue;
        }

        /* Strip @warp and #iteration suffixes — these are selection hints
         * for the generation pipeline, not the extractor. Per [[ADR-0008]]. */
        {
            char *at = strchr(reg_str, '@');
            if (at) *at = '\0';
            char *hash = strchr(reg_str, '#');
            if (hash) *hash = '\0';
        }

        int reg_num = parse_reg_name(reg_str);
        if (reg_num < 0) {
            fprintf(stderr, "WARNING: invalid register '%s' in probe spec\n", reg_str);
            continue;
        }

        if (is_mem_probe) {
            /* Memory probes go to a separate list; mem_space and is_store
             * are filled at instrumentation time from Instr metadata. */
            mem_probe_points.push_back({instr_idx, ipoint, reg_num, 0, false});
            continue;
        }

        /* Merge with existing probe at same (instr_idx, point) if any */
        ProbeKey key = {instr_idx, (int)rec_type};
        auto it = probe_map.find(key);
        if (it != probe_map.end()) {
            probe_points[it->second].reg_nums.push_back(reg_num);
        } else {
            int idx = (int)probe_points.size();
            probe_points.push_back({instr_idx, ipoint, rec_type, {reg_num}});
            probe_map[key] = idx;
        }
    }
}

/* ── SASS listing ── */

static void emit_sass_listing(CUcontext ctx, CUfunction func) {
    const char *name = nvbit_get_func_name(ctx, func, false);
    const char *mangled = nvbit_get_func_name(ctx, func, true);

    func_config_t config;
    nvbit_get_func_config(ctx, func, &config);

    const auto &instrs = nvbit_get_instrs(ctx, func);

    jw_init(&jw, out);
    jw_obj_start(&jw);
    jw_key_string(&jw, "type", "sass_listing");
    jw_key_string(&jw, "func", name);
    jw_key_string(&jw, "mangled", mangled);
    jw_key_uint(&jw, "num_registers", config.num_registers);
    jw_key_arr(&jw, "instructions");

    for (size_t i = 0; i < instrs.size(); i++) {
        auto *instr = instrs[i];
        jw_obj_start(&jw);
        jw_key_uint(&jw, "idx", instr->getIdx());
        jw_key_uint(&jw, "offset", instr->getOffset());
        jw_key_int(&jw, "size", instr->getSize());
        jw_key_string(&jw, "sass", instr->getSass());
        jw_key_string(&jw, "opcode", instr->getOpcode());
        jw_key_string(&jw, "opcode_short", instr->getOpcodeShort());

        if (instr->isLoad()) jw_key_bool(&jw, "load", true);
        if (instr->isStore()) jw_key_bool(&jw, "store", true);
        auto ms = instr->getMemorySpace();
        if (ms != InstrType::MemorySpace::NONE) {
            jw_key_string(&jw, "mem_space", InstrType::MemorySpaceStr[static_cast<int>(ms)]);
        }
        if (instr->hasPred()) {
            jw_key_obj(&jw, "pred");
            jw_key_int(&jw, "num", instr->getPredNum());
            jw_key_bool(&jw, "neg", instr->isPredNeg());
            jw_key_bool(&jw, "uniform", instr->isPredUniform());
            jw_obj_end(&jw);
        }

        jw_key_arr(&jw, "operands");
        int nops = instr->getNumOperands();
        for (int j = 0; j < nops; j++) {
            const auto *op = instr->getOperand(j);
            jw_obj_start(&jw);
            jw_key_string(&jw, "type", InstrType::OperandTypeStr[static_cast<int>(op->type)]);
            jw_key_string(&jw, "str", op->str);
            jw_key_int(&jw, "nbytes", op->nbytes);

            switch (op->type) {
            case InstrType::OperandType::REG:
                jw_key_int(&jw, "reg", op->u.reg.num);
                break;
            case InstrType::OperandType::UREG:
                jw_key_int(&jw, "ureg", op->u.reg.num);
                break;
            case InstrType::OperandType::PRED:
                jw_key_int(&jw, "pred", op->u.pred.num);
                break;
            case InstrType::OperandType::UPRED:
                jw_key_int(&jw, "upred", op->u.pred.num);
                break;
            case InstrType::OperandType::IMM_UINT64:
                jw_key_uint64(&jw, "imm", op->u.imm_uint64.value);
                break;
            case InstrType::OperandType::CBANK:
                jw_key_int(&jw, "cbank_id", op->u.cbank.id);
                jw_key_int(&jw, "cbank_offset", op->u.cbank.imm_offset);
                break;
            default:
                break;
            }
            jw_obj_end(&jw);
        }
        jw_arr_end(&jw); /* operands */
        jw_obj_end(&jw); /* instruction */
    }
    jw_arr_end(&jw); /* instructions */
    jw_obj_end(&jw); /* sass_listing */
    jw_newline(&jw);
}

/* ── Instrumentation ── */

void instrument_function_if_needed(CUcontext ctx, CUfunction func) {
    std::vector<CUfunction> related = nvbit_get_related_functions(ctx, func);
    related.push_back(func);

    for (auto f : related) {
        if (!already_instrumented.insert(f).second) continue;

        const auto &instrs = nvbit_get_instrs(ctx, f);

        /* Get register count for full-file probes */
        func_config_t config = {};
        nvbit_get_func_config(ctx, f, &config);
        int nregs = (int)config.num_registers;

        /* Store SASS strings for receiver thread */
        for (auto *instr : instrs) {
            instr_sass_map[instr->getIdx()] = instr->getSass();
        }

        if (probe_points.empty()) {
            /* No probe spec: probe full register file AFTER every instruction */
            for (auto *instr : instrs) {
                const char *opcode_short = instr->getOpcodeShort();
                if (strcmp(opcode_short, "NOP") == 0) continue;
                if (strcmp(opcode_short, "EXIT") == 0) continue;
                if (strcmp(opcode_short, "BRA") == 0) continue;

                int idx = instr->getIdx();
                std::vector<int> regs;
                for (int r = 0; r < nregs && r < MAX_PROBE_REGS; r++) {
                    regs.push_back(r);
                }

                ProbeKey key = {idx, (int)REC_AFTER};
                int pidx = (int)probe_points.size();
                probe_points.push_back({idx, IPOINT_AFTER, REC_AFTER, regs});
                probe_map[key] = pidx;
            }
        }

        /* Inject probe calls */
        for (int pi = 0; pi < (int)probe_points.size(); pi++) {
            auto &pp = probe_points[pi];
            for (auto *instr : instrs) {
                if ((int)instr->getIdx() != pp.instr_idx) continue;

                if (verbose) {
                    fprintf(stderr, "[ext] probe: idx=%d point=%s regs=[",
                            pp.instr_idx, pp.point == IPOINT_BEFORE ? "before" : "after");
                    for (size_t i = 0; i < pp.reg_nums.size(); i++) {
                        if (i > 0) fprintf(stderr, ",");
                        int enc = pp.reg_nums[i];
                        fprintf(stderr, "%s%d", IS_UNIFORM_REG(enc) ? "UR" : "R", RAW_REG_NUM(enc));
                    }
                    fprintf(stderr, "]\n");
                }

                nvbit_insert_call(instr, "probe_regs", pp.point);
                nvbit_add_call_arg_guard_pred_val(instr);
                nvbit_add_call_arg_const_val32(instr, pp.instr_idx);
                nvbit_add_call_arg_const_val32(instr, (int32_t)pp.rec_type);
                nvbit_add_call_arg_pred_reg(instr);
                nvbit_add_call_arg_const_val64(instr, (uint64_t)&channel_dev);
                nvbit_add_call_arg_const_val32(instr, (int32_t)pp.reg_nums.size());

                /* Pass register indices as fixed args (padded to 16) */
                for (int i = 0; i < MAX_PROBE_REGS; i++) {
                    int reg_num = (i < (int)pp.reg_nums.size()) ? pp.reg_nums[i] : 0;
                    nvbit_add_call_arg_const_val32(instr, reg_num);
                }

                /* Per [[WI-2026-03-31-003]]: pre-computed per-probe counter slice.
                 * Passed as two 32-bit halves to avoid alignment issues. */
                uint64_t pc = d_iter_counters
                    ? (uint64_t)(d_iter_counters + pi * MAX_CTA_WARPS) : 0;
                nvbit_add_call_arg_const_val32(instr, (int32_t)(pc & 0xFFFFFFFF));
                nvbit_add_call_arg_const_val32(instr, (int32_t)(pc >> 32));
                break;
            }
        }

        /* Per [[WI-2026-03-30-002]]: inject memory address probes */
        for (int mi = 0; mi < (int)mem_probe_points.size(); mi++) {
            auto &mp = mem_probe_points[mi];
            for (auto *instr : instrs) {
                if ((int)instr->getIdx() != mp.instr_idx) continue;

                /* Validate that instruction is actually a load or store */
                if (!instr->isLoad() && !instr->isStore()) {
                    fprintf(stderr, "WARNING: mem probe at instr %d but instruction is not a load/store, skipping\n",
                            mp.instr_idx);
                    break;
                }

                /* Fill mem_space and is_store from instruction metadata */
                mp.mem_space = (int)instr->getMemorySpace();
                mp.is_store = instr->isStore();

                if (verbose) {
                    fprintf(stderr, "[ext] mem_probe: idx=%d %s reg=%s%d space=%d\n",
                            mp.instr_idx, mp.is_store ? "store" : "load",
                            IS_UNIFORM_REG(mp.reg_num) ? "UR" : "R",
                            RAW_REG_NUM(mp.reg_num), mp.mem_space);
                }

                nvbit_insert_call(instr, "probe_mem", mp.point);
                nvbit_add_call_arg_guard_pred_val(instr);
                nvbit_add_call_arg_const_val32(instr, mp.instr_idx);
                nvbit_add_call_arg_const_val32(instr, mp.mem_space);
                nvbit_add_call_arg_const_val32(instr, mp.is_store ? 1 : 0);
                nvbit_add_call_arg_const_val64(instr, (uint64_t)&channel_dev);
                nvbit_add_call_arg_const_val32(instr, mp.reg_num);
                nvbit_add_call_arg_mref_addr64(instr);

                /* Per [[WI-2026-03-31-003]]: pre-computed per-probe counter slice */
                int mem_probe_idx = (int)(probe_points.size() + mi);
                uint64_t mpc = d_iter_counters
                    ? (uint64_t)(d_iter_counters + mem_probe_idx * MAX_CTA_WARPS) : 0;
                nvbit_add_call_arg_const_val32(instr, (int32_t)(mpc & 0xFFFFFFFF));
                nvbit_add_call_arg_const_val32(instr, (int32_t)(mpc >> 32));
                break;
            }
        }
    }
}

/* ── Output buffer emission (thread-safe) ── */

static void _emit_output_buffer(const OutputSpec &spec, const std::vector<uint8_t> &data) {
    pthread_mutex_lock(&out_mutex);
    jw_init(&jw, out);
    jw_obj_start(&jw);
    jw_key_string(&jw, "type", "output_buffer");
    jw_key_string(&jw, "name", spec.name.c_str());
    jw_key_uint(&jw, "n", (uint32_t)spec.n);
    jw_key_uint(&jw, "bits", (uint32_t)spec.bits);
    jw_key_arr(&jw, "data");
    if (spec.bits == 64) {
        const uint64_t *d = (const uint64_t *)data.data();
        for (int i = 0; i < spec.n; i++) jw_uint64(&jw, d[i]);
    } else if (spec.bits == 32) {
        const uint32_t *d = (const uint32_t *)data.data();
        for (int i = 0; i < spec.n; i++) jw_uint(&jw, d[i]);
    } else if (spec.bits == 16) {
        const uint16_t *d = (const uint16_t *)data.data();
        for (int i = 0; i < spec.n; i++) jw_uint(&jw, (uint32_t)d[i]);
    } else if (spec.bits == 8) {
        const uint8_t *d = data.data();
        for (int i = 0; i < spec.n; i++) jw_uint(&jw, (uint32_t)d[i]);
    } else { /* bits == 4: nvfp4 packed, 2 elements per byte, low nibble first */
        const uint8_t *d = data.data();
        for (int i = 0; i < spec.n; i++) {
            uint8_t byte = d[i / 2];
            uint32_t nibble = (i % 2 == 0) ? (byte & 0xF) : (byte >> 4);
            jw_uint(&jw, nibble);
        }
    }
    jw_arr_end(&jw);
    jw_obj_end(&jw);
    jw_newline(&jw);
    pthread_mutex_unlock(&out_mutex);
}

/* ── Channel receiver ── */

__global__ void flush_channel() {
    probe_record_t rec = {};
    rec.cta_id_x = -1;
    channel_dev.push(&rec, sizeof(probe_record_t));
    channel_dev.flush();
}

static bool cta_matches(int32_t x, int32_t y, int32_t z) {
    if (target_cta_x >= 0 && x != target_cta_x) return false;
    if (target_cta_y >= 0 && y != target_cta_y) return false;
    if (target_cta_z >= 0 && z != target_cta_z) return false;
    return true;
}

void *recv_thread_fun(void *) {
    char *buf = (char *)malloc(channel_size);
    while (recv_state == RecvState::WORKING) {
        uint32_t nbytes = channel_host.recv(buf, channel_size);
        if (nbytes > 0) {
            uint32_t off = 0;
            while (off < nbytes) {
                /* Peek at record_type (offset 20 bytes: 5 × int32) to dispatch */
                int32_t rec_type = *(int32_t *)&buf[off + 5 * sizeof(int32_t)];
                /* Sentinel: cta_id_x == -1 */
                int32_t cta_x = *(int32_t *)&buf[off];
                if (cta_x == -1) break;
                total_records++;

                if (rec_type == REC_MEM) {
                    /* Per [[WI-2026-03-30-002]]: memory address record */
                    mem_probe_record_t *mrec = (mem_probe_record_t *)&buf[off];

                    if (cta_matches(mrec->cta_id_x, mrec->cta_id_y, mrec->cta_id_z) &&
                        (target_warp < 0 || mrec->warp_id == target_warp)) {

                        const char *mem_space_str = "UNKNOWN";
                        if (mrec->mem_space >= 0 && mrec->mem_space <= 11) {
                            static const char *spaces[] = {
                                "NONE","LOCAL","GENERIC","GLOBAL","SHARED","CONSTANT",
                                "GLOBAL_TO_SHARED","SURFACE","TEXTURE",
                                "DISTRIBUTED_SHARED","TENSOR_MEM","TENSOR_CORE_MEM"
                            };
                            mem_space_str = spaces[mrec->mem_space];
                        }

                        pthread_mutex_lock(&out_mutex);
                        jw_init(&jw, out);
                        jw_obj_start(&jw);
                        jw_key_string(&jw, "type", "mem_access");
                        jw_key_int(&jw, "instr_idx", mrec->instr_idx);

                        auto it = instr_sass_map.find(mrec->instr_idx);
                        jw_key_string(&jw, "sass", (it != instr_sass_map.end()) ? it->second.c_str() : "");

                        jw_key(&jw, "cta"); jw_arr_start(&jw);
                        jw_int(&jw, mrec->cta_id_x); jw_int(&jw, mrec->cta_id_y); jw_int(&jw, mrec->cta_id_z);
                        jw_arr_end(&jw);
                        jw_key_int(&jw, "warp", mrec->warp_id);
                        jw_key_string(&jw, "mem_space", mem_space_str);
                        jw_key_bool(&jw, "is_store", mrec->is_store);
                        jw_key_uint(&jw, "active_mask", mrec->active_mask);
                        jw_key_int(&jw, "iteration", mrec->iteration);

                        int raw_num = RAW_REG_NUM(mrec->reg_num);
                        const char *prefix = IS_UNIFORM_REG(mrec->reg_num) ? "UR" : "R";
                        char reg_name[8];
                        snprintf(reg_name, sizeof(reg_name), "%s%d", prefix, raw_num);
                        jw_key_string(&jw, "reg", reg_name);

                        jw_key_arr(&jw, "addrs");
                        for (int t = 0; t < 32; t++) {
                            if (!(mrec->active_mask & (1u << t)))
                                jw_string(&jw, "INACTIVE");
                            else
                                jw_hex64(&jw, mrec->addrs[t]);
                        }
                        jw_arr_end(&jw);

                        jw_key_arr(&jw, "values");
                        for (int t = 0; t < 32; t++) {
                            if (!(mrec->active_mask & (1u << t)))
                                jw_string(&jw, "INACTIVE");
                            else
                                jw_uint(&jw, mrec->reg_vals[t]);
                        }
                        jw_arr_end(&jw);

                        jw_obj_end(&jw);
                        jw_newline(&jw);
                        pthread_mutex_unlock(&out_mutex);
                    }
                    off += sizeof(mem_probe_record_t);
                } else {
                    /* Register state record (REC_BEFORE / REC_AFTER) */
                    probe_record_t *rec = (probe_record_t *)&buf[off];

                    if (cta_matches(rec->cta_id_x, rec->cta_id_y, rec->cta_id_z) &&
                        (target_warp < 0 || rec->warp_id == target_warp)) {

                        const char *type_str = (rec->record_type == REC_BEFORE) ? "before" : "after";

                        pthread_mutex_lock(&out_mutex);
                        jw_init(&jw, out);
                        jw_obj_start(&jw);
                        jw_key_string(&jw, "type", "reg_state");
                        jw_key_string(&jw, "point", type_str);
                        jw_key_int(&jw, "instr_idx", rec->instr_idx);

                        auto it = instr_sass_map.find(rec->instr_idx);
                        jw_key_string(&jw, "sass", (it != instr_sass_map.end()) ? it->second.c_str() : "");

                        jw_key(&jw, "cta"); jw_arr_start(&jw);
                        jw_int(&jw, rec->cta_id_x); jw_int(&jw, rec->cta_id_y); jw_int(&jw, rec->cta_id_z);
                        jw_arr_end(&jw);
                        jw_key_int(&jw, "warp", rec->warp_id);
                        jw_key_int(&jw, "pred_reg", rec->pred_reg);
                        jw_key_uint(&jw, "active_mask", rec->active_mask);
                        jw_key_int(&jw, "iteration", rec->iteration);

                        jw_key_arr(&jw, "regs");
                        for (int r = 0; r < rec->num_regs; r++) {
                            int encoded = rec->reg_nums[r];
                            int raw_num = RAW_REG_NUM(encoded);
                            const char *prefix = IS_UNIFORM_REG(encoded) ? "UR" : "R";
                            char reg_name[8];
                            snprintf(reg_name, sizeof(reg_name), "%s%d", prefix, raw_num);

                            jw_obj_start(&jw);
                            jw_key_string(&jw, "reg", reg_name);
                            jw_key_int(&jw, "num", raw_num);
                            jw_key_arr(&jw, "values");
                            for (int t = 0; t < 32; t++) {
                                if (!(rec->active_mask & (1u << t))) {
                                    jw_string(&jw, "INACTIVE");
                                } else {
                                    jw_uint(&jw, rec->reg_vals[t][r]);
                                }
                            }
                            jw_arr_end(&jw);
                            jw_obj_end(&jw);
                        }
                        jw_arr_end(&jw); /* regs */
                        jw_obj_end(&jw); /* reg_state */
                        jw_newline(&jw);
                        pthread_mutex_unlock(&out_mutex);
                    }
                    off += sizeof(probe_record_t);
                }
            }
        }
    }
    free(buf);
    recv_state = RecvState::FINISHED;
    return NULL;
}

/* ── NVBit callbacks ── */

void nvbit_at_init() {
    setenv("CUDA_MANAGED_FORCE_DEVICE_ALLOC", "1", 1);

    auto *old_buf = std::cout.rdbuf();
    std::cout.rdbuf(std::cerr.rdbuf());

    GET_VAR_INT(target_cta_x, "TARGET_CTA_X", -1, "Filter CTA X (-1 = all)");
    GET_VAR_INT(target_cta_y, "TARGET_CTA_Y", -1, "Filter CTA Y (-1 = all)");
    GET_VAR_INT(target_cta_z, "TARGET_CTA_Z", -1, "Filter CTA Z (-1 = all)");
    GET_VAR_INT(target_warp, "TARGET_WARP", -1, "Filter warp ID (-1 = all)");
    GET_VAR_INT(verbose, "TOOL_VERBOSE", 0, "Enable verbosity inside the tool");
    GET_VAR_STR(output_file, "OUTPUT_FILE", "Output file for JSON (default: stdout)");
    GET_VAR_STR(probe_spec, "PROBE_SPEC", "Probe points: after:12:R3,before:16:R0 (empty = full register file)");
    GET_VAR_STR(dump_outputs_spec, "DUMP_OUTPUTS", "Output buffers to capture: name:arg_idx:n:bits[,...] per [[RFC-0001:C-OUTPUT-CAPTURE]]");

    /* Per [[WI-2026-03-30-003]]: configurable channel buffer */
    int channel_size_mb = 8;
    GET_VAR_INT(channel_size_mb, "CHANNEL_SIZE_MB", 8, "Channel buffer size in MB (default: 8)");
    channel_size = (long)channel_size_mb << 20;

    std::cout.rdbuf(old_buf);

    if (!output_file.empty()) {
        out = fopen(output_file.c_str(), "w");
        if (!out) {
            fprintf(stderr, "ERROR: cannot open output file %s\n", output_file.c_str());
            out = stdout;
        }
    }

    jw_init(&jw, out);

    parse_probe_spec(probe_spec);
    parse_dump_outputs(dump_outputs_spec);
    if (verbose) {
        fprintf(stderr, "[ext] Parsed %zu probe points, %zu output captures\n",
                probe_points.size(), output_specs.size());
    }
}

void nvbit_tool_init(CUcontext ctx) {
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&cuda_event_mutex, &attr);

    recv_state = RecvState::WORKING;
    channel_host.init(0, channel_size, &channel_dev, recv_thread_fun, NULL);
    nvbit_set_tool_pthread(channel_host.get_thread());

    /* Per [[WI-2026-03-31-003]]: allocate iteration counter buffer */
    cudaError_t merr = cudaMalloc(&d_iter_counters, ITER_BUF_SIZE * sizeof(int32_t));
    if (merr != cudaSuccess) {
        fprintf(stderr, "[ext] WARNING: cudaMalloc iter counters failed: %s, disabling iteration tracking\n",
                cudaGetErrorString(merr));
        d_iter_counters = nullptr;
    } else {
        cudaMemset(d_iter_counters, 0, ITER_BUF_SIZE * sizeof(int32_t));
    }
}

void nvbit_at_cuda_event(CUcontext ctx, int is_exit, nvbit_api_cuda_t cbid,
                         const char *name, void *params, CUresult *pStatus) {
    pthread_mutex_lock(&cuda_event_mutex);
    if (skip_callback_flag) {
        pthread_mutex_unlock(&cuda_event_mutex);
        return;
    }
    skip_callback_flag = true;

    if (cbid == API_CUDA_cuLaunch || cbid == API_CUDA_cuLaunchKernel_ptsz ||
        cbid == API_CUDA_cuLaunchGrid || cbid == API_CUDA_cuLaunchGridAsync ||
        cbid == API_CUDA_cuLaunchKernel ||
        cbid == API_CUDA_cuLaunchKernelEx ||
        cbid == API_CUDA_cuLaunchKernelEx_ptsz) {

        CUfunction func;
        if (cbid == API_CUDA_cuLaunchKernelEx_ptsz ||
            cbid == API_CUDA_cuLaunchKernelEx) {
            func = ((cuLaunchKernelEx_params *)params)->f;
        } else {
            func = ((cuLaunchKernel_params *)params)->f;
        }

        if (!is_exit) {
            cudaDeviceSynchronize();
            assert(cudaGetLastError() == cudaSuccess);

            /* Per [[WI-2026-03-31-003]]: zero iteration counters before each kernel */
            if (d_iter_counters) {
                cudaMemset(d_iter_counters, 0, ITER_BUF_SIZE * sizeof(int32_t));
            }

            emit_sass_listing(ctx, func);
            instrument_function_if_needed(ctx, func);
            nvbit_enable_instrumented(ctx, func, true);
        } else {
            cudaDeviceSynchronize();
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) {
                fprintf(stderr, "Kernel error: %s\n", cudaGetErrorString(err));
                assert(0);
            }
            flush_channel<<<1, 1>>>();
            cudaDeviceSynchronize();
            assert(cudaGetLastError() == cudaSuccess);

            /* Per [[RFC-0001:C-OUTPUT-CAPTURE]]: capture and immediately write output
             * buffers under out_mutex so the write is safe even if nvbit_at_ctx_term
             * is never called (e.g., kernel program calls exit() without CUDA cleanup). */
            if (!output_specs.empty()) {
                void **kparams = nullptr;
                if (cbid == API_CUDA_cuLaunchKernelEx_ptsz ||
                    cbid == API_CUDA_cuLaunchKernelEx) {
                    kparams = ((cuLaunchKernelEx_params *)params)->kernelParams;
                } else {
                    kparams = ((cuLaunchKernel_params *)params)->kernelParams;
                }
                for (auto &spec : output_specs) {
                    void *dev_ptr = *(void **)kparams[spec.arg_idx];
                    size_t nbytes = ((size_t)spec.n * spec.bits + 7) / 8;
                    std::vector<uint8_t> host_buf(nbytes);
                    cudaError_t ce = cudaMemcpy(host_buf.data(), dev_ptr, nbytes,
                                                cudaMemcpyDeviceToHost);
                    if (ce != cudaSuccess) {
                        fprintf(stderr, "[ext] WARNING: cudaMemcpy for output '%s' failed: %s\n",
                                spec.name.c_str(), cudaGetErrorString(ce));
                        continue;
                    }
                    _emit_output_buffer(spec, host_buf);
                }
            }
        }
    }
    skip_callback_flag = false;
    pthread_mutex_unlock(&cuda_event_mutex);
}

void nvbit_at_ctx_init(CUcontext ctx) {}

void nvbit_at_ctx_term(CUcontext ctx) {
    skip_callback_flag = true;
    recv_state = RecvState::STOP;
    while (recv_state != RecvState::FINISHED)
        ;
    channel_host.destroy(false);
    skip_callback_flag = false;

    /* Fallback: write any captured buffers not yet emitted in is_exit.
     * Normally captured_buffers is empty here since is_exit emits immediately.
     * This path runs only if nvbit_at_ctx_term is reached without prior is_exit. */
    for (auto &cb : captured_buffers) {
        _emit_output_buffer(cb.spec, cb.data);
    }
    captured_buffers.clear();
}

void nvbit_at_term() {
    fprintf(stderr, "[ext] Total probe records received: %lu\n", (unsigned long)total_records);
    if (d_iter_counters) {
        cudaFree(d_iter_counters);
        d_iter_counters = nullptr;
    }
    if (out != stdout) {
        fclose(out);
        out = stdout;
    }
}

void nvbit_at_graph_node_launch(CUcontext ctx, CUfunction func,
                                CUstream stream, uint64_t launch_handle) {}
