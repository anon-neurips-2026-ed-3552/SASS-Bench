/*
 * Device-side probe function for SASS-Bench extractor.
 * Uses nvbit_read_reg() to read explicit register indices — no operand analysis.
 */

#include <stdint.h>

#include "utils/utils.h"

#define USE_ASYNC_STREAM
#include "utils/channel.hpp"

#include "nvbit_reg_rw.h"

#include "common.h"

extern "C" __device__ __noinline__ void probe_regs(
    int pred, int instr_idx, int record_type, int pred_reg_val,
    uint64_t pchannel_dev, int num_regs,
    int r0, int r1, int r2, int r3,
    int r4, int r5, int r6, int r7,
    int r8, int r9, int r10, int r11,
    int r12, int r13, int r14, int r15,
    int iter_counters_lo, int iter_counters_hi) {

    if (!pred) return;

    uint32_t active_mask = __ballot_sync(__activemask(), 1);
    const int laneid = get_laneid();
    const int first_laneid = __ffs(active_mask) - 1;

    probe_record_t rec;
    int4 cta = get_ctaid();
    rec.cta_id_x = cta.x;
    rec.cta_id_y = cta.y;
    rec.cta_id_z = cta.z;
    /* Use logical warp ID from full 3D linear thread index instead of hardware
     * warp ID (get_warpid / %warpid). Hardware warp IDs are assigned by the
     * scheduler and don't correspond to logical thread groups on all
     * architectures. Per [[WI-2026-03-30-004]]: support multi-dimensional blocks. */
    rec.warp_id = ((threadIdx.z * blockDim.x * blockDim.y
                   + threadIdx.y * blockDim.x
                   + threadIdx.x) >> 5);
    rec.instr_idx = instr_idx;
    rec.record_type = record_type;
    rec.pred_reg = pred_reg_val;
    rec.active_mask = active_mask;

    /* Per [[WI-2026-03-31-003]]: explicit loop iteration counter via global memory atomics.
     * Counter pointer passed as two 32-bit halves to avoid 64-bit alignment issues
     * on the NVBit inject function stack. */
    rec.iteration = 0;
    uint64_t iter_counters = ((uint64_t)(uint32_t)iter_counters_hi << 32) | (uint32_t)iter_counters_lo;
    if (iter_counters) {
        int cta_linear = cta.x + cta.y * gridDim.x + cta.z * gridDim.x * gridDim.y;
        int max_warps = (blockDim.x * blockDim.y * blockDim.z + 31) >> 5;
        int idx = cta_linear * max_warps + rec.warp_id;
        int iter = 0;
        if (first_laneid == laneid) {
            iter = atomicAdd(&((int *)iter_counters)[idx], 1);
        }
        rec.iteration = __shfl_sync(active_mask, iter, first_laneid);
    }

    int nr = num_regs;
    if (nr > MAX_PROBE_REGS) nr = MAX_PROBE_REGS;
    rec.num_regs = nr;

    /* Store requested register indices */
    int reg_indices[MAX_PROBE_REGS] = {r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15};
    for (int i = 0; i < nr; i++) {
        rec.reg_nums[i] = reg_indices[i];
    }

    /* Read each register by index, shuffle across active lanes.
     * Inactive lanes get 0 — the receiver uses active_mask to detect them.
     * Per [[WI-2026-03-30-001]]: uniform registers (REG_FLAG_UNIFORM set) are
     * warp-wide, so read once with nvbit_read_ureg() and broadcast to all lanes. */
    for (int i = 0; i < nr; i++) {
        int encoded = reg_indices[i];
        if (encoded & REG_FLAG_UNIFORM) {
            /* Uniform register — same value for all active lanes */
            int32_t val = nvbit_read_ureg((uint64_t)(encoded & REG_NUM_MASK));
            for (int tid = 0; tid < 32; tid++) {
                rec.reg_vals[tid][i] = (active_mask & (1u << tid))
                                        ? (uint32_t)val : 0;
            }
        } else {
            /* General-purpose register — per-lane, shuffle to collect */
            int32_t val = nvbit_read_reg((uint64_t)encoded);
            for (int tid = 0; tid < 32; tid++) {
                if (active_mask & (1u << tid)) {
                    rec.reg_vals[tid][i] = (uint32_t)__shfl_sync(active_mask, val, tid);
                } else {
                    rec.reg_vals[tid][i] = 0;
                }
            }
        }
    }

    if (first_laneid == laneid) {
        ChannelDev *channel = (ChannelDev *)pchannel_dev;
        channel->push(&rec, sizeof(probe_record_t));
    }
}

/* Per [[WI-2026-03-30-002]]: memory address + data register capture.
 * Captures per-lane effective address via nvbit_add_call_arg_mref_addr64()
 * and a single register value (dst for loads, src for stores). */
extern "C" __device__ __noinline__ void probe_mem(
    int pred, int instr_idx, int mem_space, int is_store,
    uint64_t pchannel_dev, int reg_num, uint64_t addr,
    int iter_counters_lo, int iter_counters_hi) {

    if (!pred) return;

    uint32_t active_mask = __ballot_sync(__activemask(), 1);
    const int laneid = get_laneid();
    const int first_laneid = __ffs(active_mask) - 1;

    mem_probe_record_t rec;
    int4 cta = get_ctaid();
    rec.cta_id_x = cta.x;
    rec.cta_id_y = cta.y;
    rec.cta_id_z = cta.z;
    rec.warp_id = ((threadIdx.z * blockDim.x * blockDim.y
                   + threadIdx.y * blockDim.x
                   + threadIdx.x) >> 5);
    rec.instr_idx = instr_idx;
    rec.record_type = REC_MEM;
    rec.mem_space = mem_space;
    rec.is_store = is_store;
    rec.active_mask = active_mask;
    rec.reg_num = reg_num;

    /* Per [[WI-2026-03-31-003]]: explicit loop iteration counter */
    rec.iteration = 0;
    rec._pad = 0;
    uint64_t iter_counters = ((uint64_t)(uint32_t)iter_counters_hi << 32) | (uint32_t)iter_counters_lo;
    if (iter_counters) {
        int cta_linear = cta.x + cta.y * gridDim.x + cta.z * gridDim.x * gridDim.y;
        int max_warps = (blockDim.x * blockDim.y * blockDim.z + 31) >> 5;
        int idx = cta_linear * max_warps + rec.warp_id;
        int iter = 0;
        if (first_laneid == laneid) {
            iter = atomicAdd(&((int *)iter_counters)[idx], 1);
        }
        rec.iteration = __shfl_sync(active_mask, iter, first_laneid);
    }

    /* Collect per-lane addresses and register values via shuffle.
     * Handle REG_FLAG_UNIFORM the same way as probe_regs. */
    int32_t reg_val;
    if (reg_num & REG_FLAG_UNIFORM) {
        reg_val = nvbit_read_ureg((uint64_t)(reg_num & REG_NUM_MASK));
    } else {
        reg_val = nvbit_read_reg((uint64_t)reg_num);
    }
    for (int tid = 0; tid < 32; tid++) {
        if (active_mask & (1u << tid)) {
            /* Address is 64-bit; shuffle high and low 32-bit halves */
            uint32_t lo = __shfl_sync(active_mask, (uint32_t)(addr & 0xFFFFFFFF), tid);
            uint32_t hi = __shfl_sync(active_mask, (uint32_t)(addr >> 32), tid);
            rec.addrs[tid] = ((uint64_t)hi << 32) | lo;
            rec.reg_vals[tid] = (uint32_t)__shfl_sync(active_mask, reg_val, tid);
        } else {
            rec.addrs[tid] = 0;
            rec.reg_vals[tid] = 0;
        }
    }

    if (first_laneid == laneid) {
        ChannelDev *channel = (ChannelDev *)pchannel_dev;
        channel->push(&rec, sizeof(mem_probe_record_t));
    }
}
