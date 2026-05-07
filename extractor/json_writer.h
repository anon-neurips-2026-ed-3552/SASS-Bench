/*
 * Minimal JSON writer for NVBit extractor output.
 * Per [[WI-2026-03-31-001]]: replaces hand-rolled jprintf with safe
 * nesting, automatic comma tracking, and proper string escaping.
 *
 * Usage:
 *   jw_t w;
 *   jw_init(&w, fp);
 *   jw_obj_start(&w);
 *   jw_key_string(&w, "type", "reg_state");
 *   jw_key_int(&w, "instr_idx", 12);
 *   jw_key(&w, "values"); jw_arr_start(&w);
 *   for (...) jw_uint(&w, val);
 *   jw_arr_end(&w);
 *   jw_obj_end(&w);
 *   jw_newline(&w);
 */

#pragma once
#include <stdint.h>
#include <stdio.h>
#include <stdbool.h>

#define JW_MAX_DEPTH 16

typedef struct {
    FILE *f;
    int depth;
    bool need_comma[JW_MAX_DEPTH];
} jw_t;

static inline void jw_init(jw_t *w, FILE *f) {
    w->f = f;
    w->depth = 0;
    w->need_comma[0] = false;
}

/* ── Internal: emit comma separator if needed ── */

static inline void jw_sep_(jw_t *w) {
    if (w->need_comma[w->depth])
        fputc(',', w->f);
    w->need_comma[w->depth] = true;
}

/* ── Containers ── */

static inline void jw_obj_start(jw_t *w) {
    jw_sep_(w);
    fputc('{', w->f);
    w->depth++;
    w->need_comma[w->depth] = false;
}

static inline void jw_obj_end(jw_t *w) {
    fputc('}', w->f);
    w->depth--;
}

static inline void jw_arr_start(jw_t *w) {
    jw_sep_(w);
    fputc('[', w->f);
    w->depth++;
    w->need_comma[w->depth] = false;
}

static inline void jw_arr_end(jw_t *w) {
    fputc(']', w->f);
    w->depth--;
}

/* ── Object key (always followed by a value) ── */

static inline void jw_key(jw_t *w, const char *k) {
    jw_sep_(w);
    fprintf(w->f, "\"%s\":", k);
    /* Suppress comma before the value that follows this key. */
    w->need_comma[w->depth] = false;
}

/* ── Primitives ── */

static inline void jw_string(jw_t *w, const char *s) {
    jw_sep_(w);
    fputc('"', w->f);
    for (; *s; s++) {
        switch (*s) {
        case '"':  fputs("\\\"", w->f); break;
        case '\\': fputs("\\\\", w->f); break;
        case '\n': fputs("\\n", w->f);  break;
        case '\r': fputs("\\r", w->f);  break;
        case '\t': fputs("\\t", w->f);  break;
        default:   fputc(*s, w->f);     break;
        }
    }
    fputc('"', w->f);
}

static inline void jw_int(jw_t *w, int32_t v) {
    jw_sep_(w);
    fprintf(w->f, "%d", v);
}

static inline void jw_uint(jw_t *w, uint32_t v) {
    jw_sep_(w);
    fprintf(w->f, "%u", v);
}

static inline void jw_uint64(jw_t *w, uint64_t v) {
    jw_sep_(w);
    fprintf(w->f, "%lu", (unsigned long)v);
}

static inline void jw_bool(jw_t *w, bool v) {
    jw_sep_(w);
    fputs(v ? "true" : "false", w->f);
}

/* ── Convenience: key + value ── */

static inline void jw_key_string(jw_t *w, const char *k, const char *v) {
    jw_key(w, k); jw_string(w, v);
}

static inline void jw_key_int(jw_t *w, const char *k, int32_t v) {
    jw_key(w, k); jw_int(w, v);
}

static inline void jw_key_uint(jw_t *w, const char *k, uint32_t v) {
    jw_key(w, k); jw_uint(w, v);
}

static inline void jw_key_uint64(jw_t *w, const char *k, uint64_t v) {
    jw_key(w, k); jw_uint64(w, v);
}

static inline void jw_key_bool(jw_t *w, const char *k, bool v) {
    jw_key(w, k); jw_bool(w, v);
}

/* ── Convenience: key + start container ── */

static inline void jw_key_arr(jw_t *w, const char *k) {
    jw_key(w, k); jw_arr_start(w);
}

static inline void jw_key_obj(jw_t *w, const char *k) {
    jw_key(w, k); jw_obj_start(w);
}

/* ── JSONL helpers ── */

static inline void jw_newline(jw_t *w) {
    fputc('\n', w->f);
    fflush(w->f);
}

/* ── Hex string (for memory addresses) ── */

static inline void jw_hex64(jw_t *w, uint64_t v) {
    jw_sep_(w);
    fprintf(w->f, "\"0x%lx\"", (unsigned long)v);
}
