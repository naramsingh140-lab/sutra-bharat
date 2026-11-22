/*
 * C-Sutra Runtime Header (v10.0.0)
 * Embedded C11 runtime used by `sutra build` when compiling .sutra -> native machine code.
 * Zero Python dependency!
 */
#ifndef CSUTRA_RUNTIME_H
#define CSUTRA_RUNTIME_H

#define _POSIX_C_SOURCE 200809L
#include <ctype.h>
#include <math.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static jmp_buf cs_err_jmp;
static char cs_err_msg[512];
static int cs_err_active = 0;

_Noreturn static void cs_error(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(cs_err_msg, sizeof(cs_err_msg), fmt, ap);
    va_end(ap);
    if (cs_err_active) longjmp(cs_err_jmp, 1);
    fprintf(stderr, "C-Sutra Runtime Error: %s\n", cs_err_msg);
    exit(1);
}

static char *cs_strdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (!p) cs_error("Out of memory");
    memcpy(p, s, n);
    return p;
}

typedef enum { CS_NULL, CS_BOOL, CS_NUM, CS_STR, CS_LIST, CS_DICT } CsType;

typedef struct CsList CsList;
typedef struct CsDict CsDict;
typedef struct {
    CsType type;
    union {
        int b;
        double num;
        char *str;
        CsList *list;
        CsDict *dict;
    } as;
} CsVal;

struct CsList {
    CsVal *items;
    int len;
    int cap;
};

static inline CsVal cs_null(void) { CsVal v; v.type = CS_NULL; v.as.num = 0; return v; }
static inline CsVal cs_bool(int b) { CsVal v; v.type = CS_BOOL; v.as.b = b ? 1 : 0; return v; }
static inline CsVal cs_num(double d) { CsVal v; v.type = CS_NUM; v.as.num = d; return v; }
static inline CsVal cs_str(const char *s) { CsVal v; v.type = CS_STR; v.as.str = cs_strdup(s); return v; }


static char *cs_val_to_str(CsVal v, int repr_mode);
typedef struct { char *key; CsVal val; } CsDictEntry;
struct CsDict { CsDictEntry *entries; int len; int cap; };

static inline CsVal cs_dict_new(int n, ...) {
    CsVal v; v.type = CS_DICT;
    v.as.dict = (CsDict *)calloc(1, sizeof(CsDict));
    v.as.dict->cap = n > 4 ? n : 4;
    v.as.dict->entries = (CsDictEntry *)calloc((size_t)v.as.dict->cap, sizeof(CsDictEntry));
    va_list ap; va_start(ap, n);
    for (int i = 0; i < n; i++) {
        CsVal kv = va_arg(ap, CsVal);
        CsVal vv = va_arg(ap, CsVal);
        char *ks = cs_val_to_str(kv, 0);
        int found = 0;
        for (int j = 0; j < v.as.dict->len; j++) {
            if (strcmp(v.as.dict->entries[j].key, ks) == 0) {
                v.as.dict->entries[j].val = vv; found = 1; break;
            }
        }
        if (!found) {
            if (v.as.dict->len >= v.as.dict->cap) {
                v.as.dict->cap *= 2;
                v.as.dict->entries = (CsDictEntry *)realloc(v.as.dict->entries, sizeof(CsDictEntry) * (size_t)v.as.dict->cap);
            }
            v.as.dict->entries[v.as.dict->len].key = ks;
            v.as.dict->entries[v.as.dict->len].val = vv;
            v.as.dict->len++;
        } else { free(ks); }
    }
    va_end(ap);
    return v;
}

static inline void cs_dict_set(CsVal d, CsVal kv, CsVal vv) {
    if (d.type != CS_DICT) cs_error("dict_set requires dict");
    char *ks = cs_val_to_str(kv, 0);
    for (int i = 0; i < d.as.dict->len; i++) {
        if (strcmp(d.as.dict->entries[i].key, ks) == 0) { d.as.dict->entries[i].val = vv; free(ks); return; }
    }
    if (d.as.dict->len >= d.as.dict->cap) {
        d.as.dict->cap *= 2;
        d.as.dict->entries = (CsDictEntry *)realloc(d.as.dict->entries, sizeof(CsDictEntry) * (size_t)d.as.dict->cap);
    }
    d.as.dict->entries[d.as.dict->len].key = ks;
    d.as.dict->entries[d.as.dict->len].val = vv;
    d.as.dict->len++;
}

static inline CsVal cs_dict_get(CsVal d, const char *k) {
    if (d.type != CS_DICT) cs_error("dict_get requires dict");
    for (int i = 0; i < d.as.dict->len; i++) {
        if (strcmp(d.as.dict->entries[i].key, k) == 0) return d.as.dict->entries[i].val;
    }
    cs_error("Key '%s' not found in dict", k);
    return cs_null();
}

static inline CsVal cs_str_upper(CsVal s) {
    if (s.type != CS_STR) cs_error("upper() requires string");
    char *out = cs_strdup(s.as.str);
    for (int i = 0; out[i]; i++) out[i] = (char)toupper((unsigned char)out[i]);
    CsVal r = cs_str(out); free(out); return r;
}
static inline CsVal cs_str_lower(CsVal s) {
    if (s.type != CS_STR) cs_error("lower() requires string");
    char *out = cs_strdup(s.as.str);
    for (int i = 0; out[i]; i++) out[i] = (char)tolower((unsigned char)out[i]);
    CsVal r = cs_str(out); free(out); return r;
}
static inline CsVal cs_str_strip(CsVal s) {
    if (s.type != CS_STR) cs_error("strip() requires string");
    const char *p = s.as.str;
    while (*p && isspace((unsigned char)*p)) p++;
    size_t len = strlen(p);
    while (len > 0 && isspace((unsigned char)p[len - 1])) len--;
    char *out = (char *)malloc(len + 1);
    memcpy(out, p, len); out[len] = '\0';
    CsVal r = cs_str(out); free(out); return r;
}

static inline CsVal cs_list_new(int n, ...) {
    CsVal v; v.type = CS_LIST;
    v.as.list = (CsList *)calloc(1, sizeof(CsList));
    v.as.list->cap = n > 4 ? n : 4;
    v.as.list->items = (CsVal *)calloc((size_t)v.as.list->cap, sizeof(CsVal));
    va_list ap; va_start(ap, n);
    for (int i = 0; i < n; i++) v.as.list->items[v.as.list->len++] = va_arg(ap, CsVal);
    va_end(ap);
    return v;
}

static inline void cs_list_append(CsVal lst, CsVal item) {
    if (lst.type != CS_LIST) cs_error("append() requires list");
    CsList *l = lst.as.list;
    if (l->len >= l->cap) {
        l->cap *= 2;
        l->items = (CsVal *)realloc(l->items, sizeof(CsVal) * (size_t)l->cap);
    }
    l->items[l->len++] = item;
}

static inline int cs_truthy(CsVal v) {
    if (v.type == CS_NULL) return 0;
    if (v.type == CS_BOOL) return v.as.b;
    if (v.type == CS_NUM) return v.as.num != 0.0;
    if (v.type == CS_STR) return v.as.str[0] != '\0';
    if (v.type == CS_LIST) return v.as.list->len > 0;
    return 1;
}

static inline double cs_as_num(CsVal v) {
    if (v.type == CS_NUM) return v.as.num;
    if (v.type == CS_BOOL) return (double)v.as.b;
    cs_error("Expected number");
    return 0.0;
}

static char *cs_val_to_str(CsVal v, int repr_mode) {
    char buf[128];
    if (v.type == CS_NULL) return cs_strdup("khali");
    if (v.type == CS_BOOL) return cs_strdup(v.as.b ? "sahi" : "galat");
    if (v.type == CS_NUM) {
        double x = v.as.num;
        if (fabs(x - round(x)) < 1e-12 && fabs(x) < 1e15) snprintf(buf, sizeof(buf), "%.0f", round(x));
        else snprintf(buf, sizeof(buf), "%.10g", x);
        return cs_strdup(buf);
    }
    if (v.type == CS_STR) {
        if (!repr_mode) return cs_strdup(v.as.str);
        size_t len = strlen(v.as.str) + 3;
        char *out = (char *)malloc(len);
        snprintf(out, len, "'%s'", v.as.str);
        return out;
    }
    if (v.type == CS_LIST) {
        size_t cap = 64, len = 1;
        char *out = (char *)malloc(cap); out[0] = '['; out[1] = '\0';
        for (int i = 0; i < v.as.list->len; i++) {
            char *el = cs_val_to_str(v.as.list->items[i], 1);
            size_t elen = strlen(el);
            while (len + elen + 4 >= cap) { cap *= 2; out = (char *)realloc(out, cap); }
            if (i > 0) { strcat(out, ", "); len += 2; }
            strcat(out, el); len += elen; free(el);
        }
        strcat(out, "]");
        return out;
    }
    return cs_strdup("khali");
}

static inline void cs_dikhao(int n, ...) {
    va_list ap; va_start(ap, n);
    for (int i = 0; i < n; i++) {
        CsVal v = va_arg(ap, CsVal);
        char *s = cs_val_to_str(v, 0);
        if (i > 0) putchar(' ');
        fputs(s, stdout);
        free(s);
    }
    va_end(ap);
    putchar('\n');
}

static inline CsVal cs_add(CsVal a, CsVal b) {
    if (a.type == CS_STR && b.type == CS_STR) {
        char *buf = (char *)malloc(strlen(a.as.str) + strlen(b.as.str) + 1);
        strcpy(buf, a.as.str); strcat(buf, b.as.str);
        CsVal v = cs_str(buf); free(buf); return v;
    }
    return cs_num(cs_as_num(a) + cs_as_num(b));
}
static inline CsVal cs_sub(CsVal a, CsVal b) { return cs_num(cs_as_num(a) - cs_as_num(b)); }
static inline CsVal cs_mul(CsVal a, CsVal b) { return cs_num(cs_as_num(a) * cs_as_num(b)); }
static inline CsVal cs_div(CsVal a, CsVal b) {
    double d = cs_as_num(b);
    if (d == 0.0) cs_error("division by zero");
    return cs_num(cs_as_num(a) / d);
}
static inline CsVal cs_mod(CsVal a, CsVal b) { return cs_num(fmod(cs_as_num(a), cs_as_num(b))); }
static inline CsVal cs_pow(CsVal a, CsVal b) { return cs_num(pow(cs_as_num(a), cs_as_num(b))); }
static inline CsVal cs_purn_bhag(CsVal a, CsVal b) {
    double d = cs_as_num(b);
    if (d == 0.0) cs_error("division by zero");
    return cs_num(floor(cs_as_num(a) / d));
}
static inline CsVal cs_eq(CsVal a, CsVal b) {
    if (a.type == CS_NUM && b.type == CS_NUM) return cs_bool(fabs(a.as.num - b.as.num) < 1e-12);
    if (a.type != b.type) return cs_bool(0);
    if (a.type == CS_NULL) return cs_bool(1);
    if (a.type == CS_BOOL) return cs_bool(a.as.b == b.as.b);
    if (a.type == CS_STR) return cs_bool(strcmp(a.as.str, b.as.str) == 0);
    return cs_bool(0);
}
static inline CsVal cs_neq(CsVal a, CsVal b) { return cs_bool(!cs_eq(a, b).as.b); }
static inline CsVal cs_lt(CsVal a, CsVal b) { return cs_bool(cs_as_num(a) < cs_as_num(b)); }
static inline CsVal cs_lte(CsVal a, CsVal b) { return cs_bool(cs_as_num(a) <= cs_as_num(b)); }
static inline CsVal cs_gt(CsVal a, CsVal b) { return cs_bool(cs_as_num(a) > cs_as_num(b)); }
static inline CsVal cs_gte(CsVal a, CsVal b) { return cs_bool(cs_as_num(a) >= cs_as_num(b)); }

static inline CsVal cs_ginti1(CsVal n) {
    int stop = (int)cs_as_num(n);
    CsVal lst = cs_list_new(0);
    for (int i = 0; i < stop; i++) cs_list_append(lst, cs_num(i));
    return lst;
}
static inline CsVal cs_ginti2(CsVal a, CsVal b) {
    int start = (int)cs_as_num(a), stop = (int)cs_as_num(b);
    CsVal lst = cs_list_new(0);
    for (int i = start; i < stop; i++) cs_list_append(lst, cs_num(i));
    return lst;
}
static inline CsVal cs_lambai(CsVal v) {
    if (v.type == CS_STR) return cs_num((double)strlen(v.as.str));
    if (v.type == CS_LIST) return cs_num((double)v.as.list->len);
    if (v.type == CS_DICT) return cs_num((double)v.as.dict->len);
    cs_error("lambai() unsupported type");
    return cs_null();
}
static inline CsVal cs_index(CsVal obj, CsVal idx) {
    if (obj.type == CS_DICT) { char *ks = cs_val_to_str(idx, 0); CsVal r = cs_dict_get(obj, ks); free(ks); return r; }
    if (obj.type != CS_LIST) cs_error("Index requires list or dict");
    int i = (int)cs_as_num(idx);
    if (i < 0) i += obj.as.list->len;
    if (i < 0 || i >= obj.as.list->len) cs_error("List index out of range");
    return obj.as.list->items[i];
}
static inline CsVal cs_rupaye(CsVal amt) {
    double v = cs_as_num(amt);
    int neg = v < 0; if (neg) v = -v;
    char raw[128], out[256];
    snprintf(raw, sizeof(raw), "%.2f", v);
    char *dot = strchr(raw, '.');
    int wlen = (int)(dot - raw);
    if (wlen <= 3) { snprintf(out, sizeof(out), "%s%s", neg ? "-₹" : "₹", raw); return cs_str(out); }
    char fmt[160]; int fi = 0, rem = wlen - 3, idx = 0;
    if (rem % 2 == 1) { fmt[fi++] = raw[idx++]; if (rem > 1) fmt[fi++] = ','; }
    while (idx < wlen - 3) { fmt[fi++] = raw[idx++]; fmt[fi++] = raw[idx++]; fmt[fi++] = ','; }
    memcpy(fmt + fi, raw + wlen - 3, 4); fi += 4;
    memcpy(fmt + fi, dot + 1, 3);
    snprintf(out, sizeof(out), "%s%s", neg ? "-₹" : "₹", fmt);
    return cs_str(out);
}

#endif
