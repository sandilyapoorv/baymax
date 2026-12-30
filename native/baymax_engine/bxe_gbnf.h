#ifndef BXE_GBNF_H
#define BXE_GBNF_H

/* Clean-room byte-level `<tool_call>` XML DFA constraint for Baymax.
 * Outside `<think>...</think>`, once `<tool_call>` completes, constrains output
 * strictly to valid Qwen XML tool syntax:
 *   <function=IDENT>\n(<parameter=IDENT>VALUE</parameter>\n)*</function>\n</tool_call>
 * Arbitrary bytes are allowed inside VALUE until exact `</parameter>`.
 * Zero overhead on normal prose and `<think>` blocks.
 */
#include <stdint.h>
#include <string.h>

typedef enum {
    BXE_TG_PROSE = 0,
    BXE_TG_IN_THINK,
    BXE_TG_EXPECT_FUNC_OPEN,   /* match "\n<function=" or "<function=" */
    BXE_TG_FUNC_NAME,          /* [A-Za-z0-9_.:-]+ then '>' */
    BXE_TG_AFTER_FUNC_GT,      /* '\n' */
    BXE_TG_NEXT_TAG,           /* "<parameter=" or "</function>" */
    BXE_TG_PARAM_NAME,         /* [A-Za-z0-9_.:-]+ then '>' */
    BXE_TG_PARAM_VALUE,        /* any byte until "</parameter>" */
    BXE_TG_AFTER_PARAM_CLOSE,  /* '\n' */
    BXE_TG_AFTER_FUNC_CLOSE,   /* "\n</tool_call>" */
    BXE_TG_DONE
} bxe_tg_state;

typedef struct {
    bxe_tg_state st;
    int match_pos;
    int name_len;
    char tail[16];
    int tail_len;
} bxe_tool_dfa;

static inline void bxe_tdfa_init(bxe_tool_dfa *d, int starts_in_think) {
    memset(d, 0, sizeof(*d));
    d->st = starts_in_think ? BXE_TG_IN_THINK : BXE_TG_PROSE;
}

static inline int _bxe_is_ident(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_' || c == '.' || c == ':' || c == '-';
}

static inline void _bxe_push_tail(bxe_tool_dfa *d, char c) {
    if (d->tail_len < (int)sizeof(d->tail)) {
        d->tail[d->tail_len++] = c;
    } else {
        memmove(d->tail, d->tail + 1, sizeof(d->tail) - 1);
        d->tail[sizeof(d->tail) - 1] = c;
    }
}

static inline int _bxe_tail_ends_with(const bxe_tool_dfa *d, const char *s) {
    int n = (int)strlen(s);
    if (d->tail_len < n) return 0;
    return memcmp(d->tail + d->tail_len - n, s, (size_t)n) == 0;
}

static inline int bxe_tdfa_in_tool(const bxe_tool_dfa *d) {
    return d->st >= BXE_TG_EXPECT_FUNC_OPEN && d->st < BXE_TG_DONE;
}

/* Return 1 if byte `b` is allowed in current state, 0 if rejected. */
static inline int bxe_tdfa_allow_byte(const bxe_tool_dfa *d, unsigned char b) {
    static const char *FUNC_OPEN = "<function=";
    static const char *PARAM_CLOSE = "</tool_call>";
    switch (d->st) {
        case BXE_TG_PROSE:
        case BXE_TG_IN_THINK:
        case BXE_TG_PARAM_VALUE:
        case BXE_TG_DONE:
            return 1;
        case BXE_TG_EXPECT_FUNC_OPEN:
            if (d->match_pos == 0 && (b == '\n' || b == ' ')) return 1;
            return b == (unsigned char)FUNC_OPEN[d->match_pos];
        case BXE_TG_FUNC_NAME:
        case BXE_TG_PARAM_NAME:
            if (_bxe_is_ident(b)) return 1;
            return (d->name_len > 0 && b == '>');
        case BXE_TG_AFTER_FUNC_GT:
        case BXE_TG_AFTER_PARAM_CLOSE:
            return (b == '\n' || b == '\r');
        case BXE_TG_NEXT_TAG: {
            static const char *P = "<parameter=";
            static const char *F = "</function>";
            if (d->match_pos == 0) return b == '<';
            if (d->match_pos == 1) return b == 'p' || b == '/';
            if (d->tail_len >= 2 && d->tail[d->tail_len - d->match_pos + 1] == '/') {
                return d->match_pos < (int)strlen(F) && b == (unsigned char)F[d->match_pos];
            }
            return d->match_pos < (int)strlen(P) && b == (unsigned char)P[d->match_pos];
        }
        case BXE_TG_AFTER_FUNC_CLOSE:
            if (d->match_pos == 0 && (b == '\n' || b == ' ')) return 1;
            return d->match_pos < (int)strlen(PARAM_CLOSE) && b == (unsigned char)PARAM_CLOSE[d->match_pos];
    }
    return 1;
}

static inline void bxe_tdfa_step(bxe_tool_dfa *d, unsigned char b) {
    _bxe_push_tail(d, (char)b);
    switch (d->st) {
        case BXE_TG_IN_THINK:
            if (_bxe_tail_ends_with(d, "</think>")) d->st = BXE_TG_PROSE;
            break;
        case BXE_TG_PROSE:
            if (_bxe_tail_ends_with(d, "<think>")) {
                d->st = BXE_TG_IN_THINK;
            } else if (_bxe_tail_ends_with(d, "<tool_call>")) {
                d->st = BXE_TG_EXPECT_FUNC_OPEN;
                d->match_pos = 0;
            }
            break;
        case BXE_TG_EXPECT_FUNC_OPEN:
            if (d->match_pos == 0 && (b == '\n' || b == ' ')) break;
            if (b == (unsigned char)"<function="[d->match_pos]) {
                d->match_pos++;
                if (d->match_pos == 10) {
                    d->st = BXE_TG_FUNC_NAME;
                    d->name_len = 0;
                    d->match_pos = 0;
                }
            }
            break;
        case BXE_TG_FUNC_NAME:
            if (b == '>' && d->name_len > 0) {
                d->st = BXE_TG_AFTER_FUNC_GT;
            } else if (_bxe_is_ident(b)) {
                d->name_len++;
            }
            break;
        case BXE_TG_AFTER_FUNC_GT:
        case BXE_TG_AFTER_PARAM_CLOSE:
            if (b == '\n') {
                d->st = BXE_TG_NEXT_TAG;
                d->match_pos = 0;
            }
            break;
        case BXE_TG_NEXT_TAG:
            d->match_pos++;
            if (_bxe_tail_ends_with(d, "<parameter=")) {
                d->st = BXE_TG_PARAM_NAME;
                d->name_len = 0;
                d->match_pos = 0;
            } else if (_bxe_tail_ends_with(d, "</function>")) {
                d->st = BXE_TG_AFTER_FUNC_CLOSE;
                d->match_pos = 0;
            }
            break;
        case BXE_TG_PARAM_NAME:
            if (b == '>' && d->name_len > 0) {
                d->st = BXE_TG_PARAM_VALUE;
            } else if (_bxe_is_ident(b)) {
                d->name_len++;
            }
            break;
        case BXE_TG_PARAM_VALUE:
            if (_bxe_tail_ends_with(d, "</parameter>")) {
                d->st = BXE_TG_AFTER_PARAM_CLOSE;
                d->match_pos = 0;
            }
            break;
        case BXE_TG_AFTER_FUNC_CLOSE:
            if (d->match_pos == 0 && (b == '\n' || b == ' ')) break;
            if (b == (unsigned char)"</tool_call>"[d->match_pos]) {
                d->match_pos++;
                if (d->match_pos == 12) {
                    d->st = BXE_TG_PROSE;
                    d->match_pos = 0;
                }
            }
            break;
        case BXE_TG_DONE:
            break;
    }
}

#endif /* BXE_GBNF_H */
