/**
 * Common host-side utilities for SASS-Bench kernel binaries.
 *
 * Per [[RFC-0001:C-OUTPUT-CAPTURE]]: when CAPTURE_OUTPUT_FILE is set,
 * each kernel binary writes its output array(s) to that file in binary
 * format, in the order declared in [expected_outputs.arrays] in problem.toml.
 * Multiple output arrays are appended sequentially to the same file.
 */
#pragma once
#include <cstdio>
#include <cstdlib>

/**
 * Append raw output data to CAPTURE_OUTPUT_FILE.
 *
 * Call this once per output array, in the order arrays are declared in
 * [expected_outputs.arrays]. The file is written in append mode so multiple
 * arrays accumulate correctly.
 *
 * @param data   pointer to host-side output buffer (already DtoH-copied)
 * @param bytes  number of bytes to write
 */
static inline void capture_output(const void *data, size_t bytes) {
    const char *path = getenv("CAPTURE_OUTPUT_FILE");
    if (!path || !*path) return;
    FILE *f = fopen(path, "ab");
    if (!f) {
        fprintf(stderr, "[capture] Cannot open %s for writing\n", path);
        return;
    }
    fwrite(data, 1, bytes, f);
    fclose(f);
}
