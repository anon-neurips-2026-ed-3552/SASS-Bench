#pragma once
#include <stdint.h>

/* Maximum registers per probe record. */
#define MAX_PROBE_REGS 16

/* Per [[WI-2026-03-30-001]]: flag to distinguish uniform registers from GPRs.
 * Stored in the high bit of reg_nums[] entries.  Device- and host-side code
 * uses these macros to encode/decode. */
#define REG_FLAG_UNIFORM 0x10000
#define REG_NUM_MASK     0x0FFFF
#define IS_UNIFORM_REG(x) (((x) & REG_FLAG_UNIFORM) != 0)
#define RAW_REG_NUM(x)    ((x) & REG_NUM_MASK)

/* Record types sent over the channel */
enum RecordType : int32_t {
    REC_BEFORE = 0,
    REC_AFTER  = 1,
    REC_MEM    = 2,  /* Per [[WI-2026-03-30-002]]: memory address capture */
};

typedef struct {
    int32_t cta_id_x;
    int32_t cta_id_y;
    int32_t cta_id_z;
    int32_t warp_id;
    int32_t instr_idx;
    int32_t record_type;  /* RecordType */
    int32_t num_regs;     /* number of registers probed */
    int32_t pred_reg;     /* full predicate register (8 predicates packed) */
    uint32_t active_mask; /* which lanes were active at probe time */
    int32_t iteration;    /* Per [[WI-2026-03-31-003]]: loop iteration counter */
    int32_t reg_nums[MAX_PROBE_REGS];       /* which register indices were read */
    uint32_t reg_vals[32][MAX_PROBE_REGS];  /* 32 lanes x probed registers */
} probe_record_t;

/* Per [[WI-2026-03-30-002]]: memory address + data register capture.
 * Separate record type to avoid bloating probe_record_t. */
typedef struct {
    int32_t cta_id_x;
    int32_t cta_id_y;
    int32_t cta_id_z;
    int32_t warp_id;
    int32_t instr_idx;
    int32_t record_type;  /* always REC_MEM */
    int32_t mem_space;    /* MemorySpace enum value */
    int32_t is_store;     /* 1 for store, 0 for load */
    uint32_t active_mask;
    int32_t reg_num;      /* dst register (load) or src register (store) */
    int32_t iteration;    /* Per [[WI-2026-03-31-003]]: loop iteration counter */
    int32_t _pad;         /* alignment for addrs[] */
    uint64_t addrs[32];   /* per-lane effective addresses */
    uint32_t reg_vals[32]; /* per-lane register values */
} mem_probe_record_t;
