#pragma GCC optimize("O3,unroll-loops,no-stack-protector")
#pragma GCC target("avx2,bmi,bmi2,popcnt,fma")

#define _GNU_SOURCE
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <immintrin.h>

/* ============================================================
 * retriever_v47_simdtok.c - AVX2 SIMD bulk tokenization
 * Based on v38 (HASH_SIZE=131072, MAP_POPULATE, inverted index)
 * Optimization: SIMD-based bulk character classification + lowercasing
 * Phase 1: AVX2 marks separators & lowercases 32 bytes/cycle
 * Phase 2: scalar hash/stopword/dict on identified words only
 * ============================================================ */

#define HASH_SIZE       131072u
#define HASH_MASK       131071u
#define STOP_HASH_SIZE  2048u
#define STOP_HASH_MASK  2047u
#define ARENA_SIZE      (128 * 1024 * 1024)
#define MAX_QUERY_LEN   10000
#define MAX_SENTENCES   200000

/* ---- Lookup tables ---- */
static unsigned char char_flags[256];
static unsigned char lower_table[256];
#define CF_SPACE    1
#define CF_PUNCT    2
#define CF_UPPER    4
#define CF_DIGIT    8
#define CF_VOWEL    16
#define CF_SEP      32
#define CF_SENT_END 64

static void init_tables(void) {
    for (int i = 0; i < 256; i++) {
        unsigned char f = 0;
        if (i == ' ' || i == '\t' || i == '\n' || i == '\r' || i == '\f' || i == '\v')
            f |= CF_SPACE;
        if ((i >= 33 && i <= 47) || (i >= 58 && i <= 64) ||
            (i >= 91 && i <= 96) || (i >= 123 && i <= 126))
            f |= CF_PUNCT;
        if (i >= 'A' && i <= 'Z') f |= CF_UPPER;
        if (i >= '0' && i <= '9') f |= CF_DIGIT;
        if (i == 'a' || i == 'e' || i == 'i' || i == 'o' || i == 'u')
            f |= CF_VOWEL;
        if (i == '.' || i == '?' || i == '!' || i == '\n')
            f |= CF_SENT_END;
        char_flags[i] = f;
        lower_table[i] = (unsigned char)((i >= 'A' && i <= 'Z') ? i + 32 : i);
    }
    for (int i = 0; i < 256; i++)
        if ((char_flags[i] & CF_SPACE) || ((char_flags[i] & CF_PUNCT) && i != '\''))
            char_flags[i] |= CF_SEP;
}

/* ---- Arena allocator ---- */
static char *arena_ptr;
static void arena_init(void) {
    arena_ptr = (char *)mmap(NULL, ARENA_SIZE, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
}
static inline void *arena_alloc(size_t s) {
    s = (s + 7) & ~(size_t)7;
    char *p = arena_ptr;
    arena_ptr += s;
    return p;
}

/* ---- Stopword hash table ---- */
static unsigned int stop_hashes[STOP_HASH_SIZE];
static const char *stop_words[STOP_HASH_SIZE];

static inline unsigned int djb2(const char *s, int len) {
    unsigned int h = 5381;
    for (int i = 0; i < len; i++)
        h = ((h << 5) + h) + (unsigned char)s[i];
    return h;
}

static void load_stopwords(void) {
    int fd = open("stopList.txt", O_RDONLY);
    if (fd < 0) return;
    struct stat st;
    fstat(fd, &st);
    if (st.st_size == 0) { close(fd); return; }
    const char *d = (const char *)mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (d == MAP_FAILED) return;
    int i = 0, sz = (int)st.st_size;
    while (i < sz) {
        while (i < sz && (unsigned char)d[i] <= ' ') i++;
        if (i >= sz) break;
        int s = i;
        while (i < sz && (unsigned char)d[i] > ' ') i++;
        int len = i - s;
        unsigned int h = djb2(d + s, len);
        unsigned int idx = h & STOP_HASH_MASK;
        while (stop_words[idx]) idx = (idx + 1) & STOP_HASH_MASK;
        char *w = (char *)arena_alloc(len + 1);
        memcpy(w, d + s, len);
        w[len] = '\0';
        stop_words[idx] = w;
        stop_hashes[idx] = h;
    }
}

static inline int is_stopword(const char *w, int len, unsigned int h) {
    unsigned int idx = h & STOP_HASH_MASK;
    while (stop_words[idx]) {
        if (stop_hashes[idx] == h && stop_words[idx][len] == '\0' &&
            memcmp(stop_words[idx], w, len) == 0)
            return 1;
        idx = (idx + 1) & STOP_HASH_MASK;
    }
    return 0;
}

/* ---- Dictionary ---- */
typedef struct {
    const char *word;
    unsigned int hash;
    int index;
    int len;
} DictEntry;

static DictEntry *dict_table;
static int dict_size = 0;

static void dict_init(void) {
    dict_table = (DictEntry *)mmap(NULL, HASH_SIZE * sizeof(DictEntry),
                                   PROT_READ | PROT_WRITE,
                                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
}

static inline int dict_insert(const char *w, int len, unsigned int h) {
    unsigned int idx = h & HASH_MASK;
    while (dict_table[idx].word) {
        if (dict_table[idx].hash == h && dict_table[idx].len == len &&
            memcmp(dict_table[idx].word, w, len) == 0)
            return dict_table[idx].index;
        idx = (idx + 1) & HASH_MASK;
    }
    char *nw = (char *)arena_alloc(len + 1);
    memcpy(nw, w, len);
    nw[len] = '\0';
    dict_table[idx].word = nw;
    dict_table[idx].hash = h;
    dict_table[idx].len = len;
    dict_table[idx].index = dict_size;
    return dict_size++;
}

static inline int dict_lookup(const char *w, int len, unsigned int h) {
    unsigned int idx = h & HASH_MASK;
    while (dict_table[idx].word) {
        if (dict_table[idx].hash == h && dict_table[idx].len == len &&
            memcmp(dict_table[idx].word, w, len) == 0)
            return dict_table[idx].index;
        idx = (idx + 1) & HASH_MASK;
    }
    return -1;
}

/* ---- Inverted index ---- */
typedef struct {
    int *sent_ids;
    unsigned short *tfs;
    int count;
    int cap;
} PostingList;

static PostingList *inv_index;
static int inv_cap = 0;

static void inv_init(int cap) {
    inv_cap = cap;
    inv_index = (PostingList *)arena_alloc(cap * sizeof(PostingList));
    memset(inv_index, 0, cap * sizeof(PostingList));
}

static inline void inv_ensure(int n) {
    if (__builtin_expect(n < inv_cap, 1)) return;
    int nc = inv_cap * 2;
    if (nc <= n) nc = n + 4096;
    PostingList *p = (PostingList *)arena_alloc(nc * sizeof(PostingList));
    memcpy(p, inv_index, inv_cap * sizeof(PostingList));
    memset(p + inv_cap, 0, (nc - inv_cap) * sizeof(PostingList));
    inv_index = p;
    inv_cap = nc;
}

static inline void posting_add(int wi, int si, unsigned short tf) {
    PostingList *pl = &inv_index[wi];
    if (__builtin_expect(pl->count >= pl->cap, 0)) {
        int nc = pl->cap == 0 ? 16 : pl->cap * 2;
        int *ni = (int *)arena_alloc(nc * sizeof(int));
        unsigned short *nt = (unsigned short *)arena_alloc(nc * sizeof(unsigned short));
        if (pl->count > 0) {
            memcpy(ni, pl->sent_ids, pl->count * sizeof(int));
            memcpy(nt, pl->tfs, pl->count * sizeof(unsigned short));
        }
        pl->sent_ids = ni;
        pl->tfs = nt;
        pl->cap = nc;
    }
    pl->sent_ids[pl->count] = si;
    pl->tfs[pl->count] = tf;
    pl->count++;
}

/* ---- Sentence data ---- */
typedef struct {
    const char *orig;
    int orig_len;
    float inv_norm;
    float struct_vec[7];
    float inv_struct_norm;
} Sentence;

static Sentence *sentences;
static int sentence_count = 0;

/* ---- Scoring ---- */
typedef struct { int index; double score; } ScoreEntry;

static inline int heap_less(const ScoreEntry *a, const ScoreEntry *b) {
    return (a->score != b->score) ? (a->score < b->score) : (a->index > b->index);
}

static void heap_down(ScoreEntry *h, int sz, int i) {
    while (1) {
        int s = i, l = 2*i+1, r = 2*i+2;
        if (l < sz && heap_less(&h[l], &h[s])) s = l;
        if (r < sz && heap_less(&h[r], &h[s])) s = r;
        if (s == i) break;
        ScoreEntry t = h[i]; h[i] = h[s]; h[s] = t;
        i = s;
    }
}

static int score_cmp(const void *a, const void *b) {
    const ScoreEntry *sa = (const ScoreEntry *)a;
    const ScoreEntry *sb = (const ScoreEntry *)b;
    if (sb->score > sa->score) return 1;
    if (sb->score < sa->score) return -1;
    return sa->index - sb->index;
}

/* ============================================================
 * SIMD tokenization helpers
 * ============================================================ */

/*
 * Generate a 32-bit bitmask where bit i is set if byte i is a separator.
 * Separator = space/ctrl OR (punct && not apostrophe)
 *
 * Strategy: A byte is a separator if:
 *   - it is <= 0x20 (space, control chars, tab, newline, etc.)  OR
 *   - it is in the punct ranges: 0x21-0x2F, 0x3A-0x40, 0x5B-0x60, 0x7B-0x7E
 *     EXCEPT apostrophe (0x27)
 *
 * We use multiple range checks combined with OR.
 */
static inline __attribute__((always_inline))
unsigned int simd_sep_mask(__m256i chunk) {
    /* Check for bytes <= 0x20 (spaces/control) */
    __m256i space_thresh = _mm256_set1_epi8(0x20);
    __m256i is_space = _mm256_cmpeq_epi8(
        _mm256_max_epu8(chunk, space_thresh), space_thresh);

    /* For punct: check specific ranges. We'll use saturating subtract tricks.
     * A byte x is in [lo, hi] iff (x - lo) <= (hi - lo) (unsigned)
     * which is: max_epu8(x-lo, hi-lo) == hi-lo  ... no, let's use:
     *   _mm256_subs_epu8(set1(hi), x) | _mm256_subs_epu8(x, set1(lo)) == 0
     *   means lo <= x <= hi
     * Actually easier: (x - lo) <= (hi - lo) unsigned
     *   _mm256_cmpeq or _mm256_cmpgt is only signed...
     *
     * Best approach: use subtraction + comparison.
     * in_range(x, lo, hi): tmp = x - lo; tmp <= (hi-lo) unsigned
     * => _mm256_subs_epu8(tmp, set1(hi-lo)) == 0
     */

    /* Range 0x21-0x26 (! " # $ % &) - we exclude 0x27 which is apostrophe */
    __m256i lo1 = _mm256_set1_epi8(0x21);
    __m256i sub1 = _mm256_subs_epu8(chunk, lo1);  /* x - 0x21 saturated */
    __m256i range1 = _mm256_subs_epu8(sub1, _mm256_set1_epi8(0x05)); /* 0x26-0x21=5 */
    __m256i in1 = _mm256_cmpeq_epi8(range1, _mm256_setzero_si256());

    /* Range 0x28-0x2F ( ) * + , - . / */
    __m256i lo2 = _mm256_set1_epi8(0x28);
    __m256i sub2 = _mm256_subs_epu8(chunk, lo2);
    __m256i range2 = _mm256_subs_epu8(sub2, _mm256_set1_epi8(0x07)); /* 0x2F-0x28=7 */
    __m256i in2 = _mm256_cmpeq_epi8(range2, _mm256_setzero_si256());

    /* Range 0x3A-0x40 : ; < = > ? @ */
    __m256i lo3 = _mm256_set1_epi8(0x3A);
    __m256i sub3 = _mm256_subs_epu8(chunk, lo3);
    __m256i range3 = _mm256_subs_epu8(sub3, _mm256_set1_epi8(0x06)); /* 0x40-0x3A=6 */
    __m256i in3 = _mm256_cmpeq_epi8(range3, _mm256_setzero_si256());

    /* Range 0x5B-0x60 [ \ ] ^ _ ` */
    __m256i lo4 = _mm256_set1_epi8(0x5B);
    __m256i sub4 = _mm256_subs_epu8(chunk, lo4);
    __m256i range4 = _mm256_subs_epu8(sub4, _mm256_set1_epi8(0x05)); /* 0x60-0x5B=5 */
    __m256i in4 = _mm256_cmpeq_epi8(range4, _mm256_setzero_si256());

    /* Range 0x7B-0x7E { | } ~ */
    __m256i lo5 = _mm256_set1_epi8(0x7B);
    __m256i sub5 = _mm256_subs_epu8(chunk, lo5);
    __m256i range5 = _mm256_subs_epu8(sub5, _mm256_set1_epi8(0x03)); /* 0x7E-0x7B=3 */
    __m256i in5 = _mm256_cmpeq_epi8(range5, _mm256_setzero_si256());

    /* Combine all: is_space | in1 | in2 | in3 | in4 | in5 */
    __m256i punct_all = _mm256_or_si256(in1, in2);
    punct_all = _mm256_or_si256(punct_all, in3);
    punct_all = _mm256_or_si256(punct_all, in4);
    punct_all = _mm256_or_si256(punct_all, in5);
    __m256i sep = _mm256_or_si256(is_space, punct_all);

    return (unsigned int)_mm256_movemask_epi8(sep);
}

/* Bulk lowercase: for bytes in [A-Z], add 32 */
static inline __attribute__((always_inline))
__m256i simd_lowercase(__m256i chunk) {
    /* Identify bytes in [A=0x41, Z=0x5A] */
    __m256i lo = _mm256_set1_epi8(0x41 - 1);  /* 0x40 */
    __m256i hi = _mm256_set1_epi8(0x5A + 1);  /* 0x5B */
    /* Signed comparison: A-Z are all positive in signed, so this works */
    __m256i ge_A = _mm256_cmpgt_epi8(chunk, lo);    /* chunk > 0x40 */
    __m256i le_Z = _mm256_cmpgt_epi8(hi, chunk);    /* 0x5B > chunk */
    __m256i is_upper = _mm256_and_si256(ge_A, le_Z);
    /* Add 32 where is_upper is true (0xFF mask & 0x20 = 0x20) */
    __m256i add32 = _mm256_and_si256(is_upper, _mm256_set1_epi8(0x20));
    return _mm256_add_epi8(chunk, add32);
}

/* Count uppercase bytes in a chunk, return as bitmask for popcnt */
static inline __attribute__((always_inline))
unsigned int simd_upper_mask(__m256i chunk) {
    __m256i lo = _mm256_set1_epi8(0x40);
    __m256i hi = _mm256_set1_epi8(0x5B);
    __m256i ge_A = _mm256_cmpgt_epi8(chunk, lo);
    __m256i le_Z = _mm256_cmpgt_epi8(hi, chunk);
    __m256i is_upper = _mm256_and_si256(ge_A, le_Z);
    return (unsigned int)_mm256_movemask_epi8(is_upper);
}

/* Count digit bytes */
static inline __attribute__((always_inline))
unsigned int simd_digit_mask(__m256i chunk) {
    __m256i lo = _mm256_set1_epi8('0' - 1);  /* 0x2F */
    __m256i hi = _mm256_set1_epi8('9' + 1);  /* 0x3A */
    __m256i ge_0 = _mm256_cmpgt_epi8(chunk, lo);
    __m256i le_9 = _mm256_cmpgt_epi8(hi, chunk);
    __m256i is_digit = _mm256_and_si256(ge_0, le_9);
    return (unsigned int)_mm256_movemask_epi8(is_digit);
}

/* Count punct bytes (includes apostrophe in the count for structural features) */
static inline __attribute__((always_inline))
unsigned int simd_punct_mask(__m256i chunk) {
    /* Punct ranges: 0x21-0x2F, 0x3A-0x40, 0x5B-0x60, 0x7B-0x7E */
    __m256i lo1 = _mm256_set1_epi8(0x21);
    __m256i sub1 = _mm256_subs_epu8(chunk, lo1);
    __m256i r1 = _mm256_subs_epu8(sub1, _mm256_set1_epi8(0x0E)); /* 0x2F-0x21=14 */
    __m256i in1 = _mm256_cmpeq_epi8(r1, _mm256_setzero_si256());

    __m256i lo3 = _mm256_set1_epi8(0x3A);
    __m256i sub3 = _mm256_subs_epu8(chunk, lo3);
    __m256i r3 = _mm256_subs_epu8(sub3, _mm256_set1_epi8(0x06));
    __m256i in3 = _mm256_cmpeq_epi8(r3, _mm256_setzero_si256());

    __m256i lo4 = _mm256_set1_epi8(0x5B);
    __m256i sub4 = _mm256_subs_epu8(chunk, lo4);
    __m256i r4 = _mm256_subs_epu8(sub4, _mm256_set1_epi8(0x05));
    __m256i in4 = _mm256_cmpeq_epi8(r4, _mm256_setzero_si256());

    __m256i lo5 = _mm256_set1_epi8(0x7B);
    __m256i sub5 = _mm256_subs_epu8(chunk, lo5);
    __m256i r5 = _mm256_subs_epu8(sub5, _mm256_set1_epi8(0x03));
    __m256i in5 = _mm256_cmpeq_epi8(r5, _mm256_setzero_si256());

    __m256i all = _mm256_or_si256(in1, in3);
    all = _mm256_or_si256(all, in4);
    all = _mm256_or_si256(all, in5);
    return (unsigned int)_mm256_movemask_epi8(all);
}

/* Mask of space bytes (non-effective characters) */
static inline __attribute__((always_inline))
unsigned int simd_space_mask(__m256i chunk) {
    __m256i space_thresh = _mm256_set1_epi8(0x20);
    __m256i is_space = _mm256_cmpeq_epi8(
        _mm256_max_epu8(chunk, space_thresh), space_thresh);
    return (unsigned int)_mm256_movemask_epi8(is_space);
}

/* ---- Main ---- */
int main(void) {
    init_tables();
    arena_init();
    load_stopwords();

    /* mmap document */
    int fd = open("document.txt", O_RDONLY);
    if (fd < 0) _exit(1);
    struct stat st;
    fstat(fd, &st);
    long fsize = st.st_size;
    if (fsize == 0) _exit(0);
    const char *doc = (const char *)mmap(NULL, fsize, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
    close(fd);
    madvise((void *)doc, fsize, MADV_SEQUENTIAL);

    /* Read stdin */
    char query[MAX_QUERY_LEN];
    int qlen;
    double alpha;
    int K;
    {
        char buf[MAX_QUERY_LEN + 128];
        int total = 0, n;
        while ((n = read(STDIN_FILENO, buf + total, sizeof(buf) - total - 1)) > 0) total += n;
        buf[total] = '\0';
        int i = 0;
        qlen = 0;
        while (i < total && buf[i] != '\n') query[qlen++] = buf[i++];
        query[qlen] = '\0';
        if (i < total) i++;
        alpha = strtod(buf + i, NULL);
        while (i < total && buf[i] != '\n') i++;
        if (i < total) i++;
        K = (int)strtol(buf + i, NULL, 10);
    }

    /* Initialize */
    dict_init();
    inv_init(8192);
    sentences = (Sentence *)arena_alloc(MAX_SENTENCES * sizeof(Sentence));

    /* ---- Split sentences (fast single scan) ---- */
    int *sent_start = (int *)arena_alloc(MAX_SENTENCES * sizeof(int));
    int *sent_len_a = (int *)arena_alloc(MAX_SENTENCES * sizeof(int));
    {
        int start = 0;
        for (int i = 0; i < (int)fsize; i++) {
            if (char_flags[(unsigned char)doc[i]] & CF_SENT_END) {
                sent_start[sentence_count] = start;
                sent_len_a[sentence_count] = i - start + 1;
                sentences[sentence_count].orig = doc + start;
                sentences[sentence_count].orig_len = i - start + 1;
                sentence_count++;
                start = i + 1;
            }
        }
        if (start < (int)fsize) {
            sent_start[sentence_count] = start;
            sent_len_a[sentence_count] = (int)fsize - start;
            sentences[sentence_count].orig = doc + start;
            sentences[sentence_count].orig_len = (int)fsize - start;
            sentence_count++;
        }
    }

    /* ---- Allocate work buffers for SIMD tokenization ---- */
    /* Lowercase buffer: max sentence size. We'll process into this. */
    /* Align to 32 bytes for AVX2 stores */
    int max_sent_len = 0;
    for (int si = 0; si < sentence_count; si++)
        if (sent_len_a[si] > max_sent_len) max_sent_len = sent_len_a[si];

    /* Allocate padded buffer (pad to 32-byte multiple + 32 for overrun) */
    int lbuf_size = ((max_sent_len + 63) & ~31);
    char *lbuf = (char *)arena_alloc(lbuf_size + 32);
    /* Separator bitmask array: one bit per byte, packed into uint32s */
    int mask_words = (lbuf_size + 31) / 32;
    unsigned int *sep_mask_buf = (unsigned int *)arena_alloc(mask_words * sizeof(unsigned int));

    int tmp_cap = 512;
    int *tmp_idx = (int *)arena_alloc(tmp_cap * sizeof(int));

    /* ---- Process each sentence with SIMD ---- */
    for (int si = 0; si < sentence_count; si++) {
        const char * restrict text = doc + sent_start[si];
        const int len = sent_len_a[si];

        /* === Phase 1: SIMD bulk classification === */
        /* Process 32 bytes at a time:
         * - Produce lowercase buffer
         * - Produce separator bitmask
         * - Count structural features (upper, digit, punct, space)
         */
        int s_upper = 0, s_digit = 0, s_punct = 0, s_space = 0;
        int chunks = len / 32;
        int remainder = len - chunks * 32;

        for (int c = 0; c < chunks; c++) {
            int off = c * 32;
            __m256i chunk = _mm256_loadu_si256((const __m256i *)(text + off));

            /* Lowercase and store */
            __m256i lower = simd_lowercase(chunk);
            _mm256_storeu_si256((__m256i *)(lbuf + off), lower);

            /* Separator mask */
            sep_mask_buf[c] = simd_sep_mask(chunk);

            /* Structural counts */
            s_upper += _mm_popcnt_u32(simd_upper_mask(chunk));
            s_digit += _mm_popcnt_u32(simd_digit_mask(chunk));
            s_punct += _mm_popcnt_u32(simd_punct_mask(chunk));
            s_space += _mm_popcnt_u32(simd_space_mask(chunk));
        }

        /* Handle remainder bytes (scalar) */
        if (remainder > 0) {
            int off = chunks * 32;
            /* Load remainder into a padded 32-byte buffer */
            unsigned char pad_buf[32] __attribute__((aligned(32)));
            memset(pad_buf, 0x20, 32); /* fill with spaces (separators) */
            memcpy(pad_buf, text + off, remainder);

            __m256i chunk = _mm256_load_si256((const __m256i *)pad_buf);
            __m256i lower = simd_lowercase(chunk);

            /* Store only the valid bytes */
            unsigned char lower_out[32] __attribute__((aligned(32)));
            _mm256_store_si256((__m256i *)lower_out, lower);
            memcpy(lbuf + off, lower_out, remainder);

            /* Separator mask - only count valid bits */
            unsigned int full_mask = simd_sep_mask(chunk);
            /* Mask out padding bits beyond remainder */
            unsigned int valid_mask = (remainder >= 32) ? full_mask : (full_mask & ((1u << remainder) - 1));
            sep_mask_buf[chunks] = valid_mask;

            /* Structural counts for remainder only */
            unsigned int um = simd_upper_mask(chunk);
            unsigned int dm = simd_digit_mask(chunk);
            unsigned int pm = simd_punct_mask(chunk);
            unsigned int sm = simd_space_mask(chunk);
            unsigned int vmask = (remainder >= 32) ? 0xFFFFFFFFu : ((1u << remainder) - 1);
            s_upper += _mm_popcnt_u32(um & vmask);
            s_digit += _mm_popcnt_u32(dm & vmask);
            s_punct += _mm_popcnt_u32(pm & vmask);
            s_space += _mm_popcnt_u32(sm & vmask);
        }

        int s_eff = len - s_space; /* effective chars = total - spaces */

        /* === Phase 2: Linear scan using separator bitmask to find words === */
        /* lbuf[0..len-1] is already lowercase from Phase 1.
         * sep_mask_buf[] has 1 bits for separators.
         * We scan linearly, using the bitmask to quickly skip separators and
         * find word boundaries.
         */
        int word_count = 0, idx_count = 0;
        double total_wlen = 0, total_wlen_sq = 0, total_vowel_ratio = 0;

        int i = 0;
        while (i < len) {
            /* Skip separators using bitmask */
            int mw = i >> 5;      /* i / 32 */
            int bit = i & 31;     /* i % 32 */
            unsigned int mask = sep_mask_buf[mw];

            /* Check if current position is a separator */
            if (mask & (1u << bit)) {
                /* Find next non-separator: look for next 0-bit at or after 'bit' in sep_mask */
                /* Clear bits below 'bit', then find first 0-bit */
                unsigned int above = mask >> bit; /* bits from current pos onward in this word */
                /* Invert to find word chars, mask valid */
                unsigned int word_above = ~above;
                if (word_above == 0) {
                    /* All remaining bits in this mask-word are separators */
                    i = (mw + 1) << 5; /* jump to next 32-byte block */
                    continue;
                }
                i += __builtin_ctz(word_above);
                if (i >= len) break;
                continue; /* re-enter to process the word */
            }

            /* We're at the start of a word at position i */
            int ws = i;

            /* Find end of word: scan forward for next separator */
            /* Use bitmask to find next set bit at or after position i */
            {
                unsigned int m = sep_mask_buf[mw] >> bit;
                if (m != 0) {
                    /* Separator found within this block */
                    i += __builtin_ctz(m);
                } else {
                    /* Word extends beyond this block */
                    i = (mw + 1) << 5;
                    /* Scan subsequent blocks */
                    int total_mw = (len + 31) >> 5;
                    int nmw = mw + 1;
                    while (nmw < total_mw) {
                        unsigned int nm = sep_mask_buf[nmw];
                        if (nm != 0) {
                            i = (nmw << 5) + __builtin_ctz(nm);
                            break;
                        }
                        nmw++;
                        i = nmw << 5;
                    }
                    if (i > len) i = len;
                }
            }

            int wlen = i - ws;
            int blen = wlen < 255 ? wlen : 255;

            /* Compute hash on lowercase buffer */
            unsigned int h = 5381;
            const unsigned char *wp = (const unsigned char *)(lbuf + ws);
            for (int k = 0; k < blen; k++)
                h = ((h << 5) + h) + wp[k];

            /* Count vowels */
            int vowels = 0;
            for (int k = 0; k < blen; k++)
                vowels += (char_flags[wp[k]] >> 4) & 1;

            /* Check stopword (temporarily null-terminate) */
            char saved = lbuf[ws + blen];
            lbuf[ws + blen] = '\0';
            int stop = is_stopword(lbuf + ws, blen, h);
            lbuf[ws + blen] = saved;

            if (!stop) {
                total_wlen += blen;
                total_wlen_sq += (double)blen * blen;
                total_vowel_ratio += (double)vowels / blen;
                word_count++;

                lbuf[ws + blen] = '\0';
                int didx = dict_insert(lbuf + ws, blen, h);
                lbuf[ws + blen] = saved;

                if (__builtin_expect(idx_count >= tmp_cap, 0)) {
                    int nc = tmp_cap * 2;
                    int *nt = (int *)arena_alloc(nc * sizeof(int));
                    memcpy(nt, tmp_idx, idx_count * sizeof(int));
                    tmp_idx = nt;
                    tmp_cap = nc;
                }
                tmp_idx[idx_count++] = didx;
            }
        }

        /* Structural vector */
        float sv[7];
        if (word_count == 0) {
            memset(sv, 0, 7 * sizeof(float));
        } else {
            double avg = total_wlen / word_count;
            sv[0] = (float)avg;
            sv[1] = (float)(total_wlen_sq / word_count - avg * avg);
            sv[2] = (float)word_count;
            sv[3] = (float)(total_vowel_ratio / word_count);
            sv[4] = s_eff > 0 ? (float)((double)s_punct / s_eff) : 0.0f;
            sv[5] = s_eff > 0 ? (float)((double)s_upper / s_eff) : 0.0f;
            sv[6] = s_eff > 0 ? (float)((double)s_digit / s_eff) : 0.0f;
        }
        float mn = sv[0], mx = sv[0];
        for (int j = 1; j < 7; j++) {
            if (sv[j] < mn) mn = sv[j];
            if (sv[j] > mx) mx = sv[j];
        }
        if (mx == mn) {
            memset(sentences[si].struct_vec, 0, 7 * sizeof(float));
            sentences[si].inv_struct_norm = 0.0f;
        } else {
            float ir = 1.0f / (mx - mn);
            float norm_sq = 0.0f;
            for (int j = 0; j < 7; j++) {
                float v = (sv[j] - mn) * ir;
                sentences[si].struct_vec[j] = v;
                norm_sq += v * v;
            }
            sentences[si].inv_struct_norm = 1.0f / sqrtf(norm_sq);
        }

        /* Inverted index */
        if (idx_count == 0) {
            sentences[si].inv_norm = 0.0f;
        } else {
            /* Insertion sort */
            for (int a = 1; a < idx_count; a++) {
                int key = tmp_idx[a];
                int b = a - 1;
                while (b >= 0 && tmp_idx[b] > key) {
                    tmp_idx[b+1] = tmp_idx[b];
                    b--;
                }
                tmp_idx[b+1] = key;
            }
            float nsq = 0.0f;
            int a = 0;
            while (a < idx_count) {
                int cur = tmp_idx[a], tf = 1;
                a++;
                while (a < idx_count && tmp_idx[a] == cur) { tf++; a++; }
                inv_ensure(cur);
                posting_add(cur, si, (unsigned short)tf);
                nsq += (float)(tf * tf);
            }
            sentences[si].inv_norm = 1.0f / sqrtf(nsq);
        }
    }

    inv_ensure(dict_size);

    /* ---- Process query ---- */
    int q_word_count = 0, q_idx_count = 0;
    double q_twlen = 0, q_twlen_sq = 0, q_tvr = 0;
    {
        int i = 0;
        while (i < qlen) {
            unsigned char c = (unsigned char)query[i];
            if (char_flags[c] & CF_SEP) { i++; continue; }
            int ws = i;
            unsigned int h = 5381;
            int vowels = 0;
            while (i < qlen && !(char_flags[(unsigned char)query[i]] & CF_SEP)) {
                unsigned char lc = lower_table[(unsigned char)query[i]];
                lbuf[i - ws] = lc;
                h = ((h << 5) + h) + lc;
                if (char_flags[lc] & CF_VOWEL) vowels++;
                i++;
            }
            int wlen = i - ws, blen = wlen < 255 ? wlen : 255;
            lbuf[blen] = '\0';
            if (is_stopword(lbuf, blen, h)) continue;
            q_twlen += blen;
            q_twlen_sq += (double)blen * blen;
            q_tvr += (double)vowels / blen;
            q_word_count++;
            int didx = dict_lookup(lbuf, blen, h);
            if (didx >= 0) {
                if (q_idx_count >= tmp_cap) {
                    int nc = tmp_cap * 2;
                    int *nt = (int *)arena_alloc(nc * sizeof(int));
                    memcpy(nt, tmp_idx, q_idx_count * sizeof(int));
                    tmp_idx = nt; tmp_cap = nc;
                }
                tmp_idx[q_idx_count++] = didx;
            }
        }
    }

    /* Query normalized vector */
    int *q_indices = NULL;
    float *q_values = NULL;
    int q_nnz = 0;
    if (q_idx_count > 0) {
        for (int a = 1; a < q_idx_count; a++) {
            int key = tmp_idx[a]; int b = a-1;
            while (b >= 0 && tmp_idx[b] > key) { tmp_idx[b+1]=tmp_idx[b]; b--; }
            tmp_idx[b+1] = key;
        }
        int nnz = 1;
        for (int a = 1; a < q_idx_count; a++)
            if (tmp_idx[a] != tmp_idx[a-1]) nnz++;
        q_indices = (int *)arena_alloc(nnz * sizeof(int));
        q_values = (float *)arena_alloc(nnz * sizeof(float));
        float nsq = 0.0f;
        int k = 0, a = 0;
        while (a < q_idx_count) {
            int cur = tmp_idx[a], tf = 0;
            while (a < q_idx_count && tmp_idx[a] == cur) { tf++; a++; }
            q_indices[k] = cur;
            q_values[k] = (float)tf;
            nsq += (float)(tf * tf);
            k++;
        }
        q_nnz = nnz;
        float inv_n = 1.0f / sqrtf(nsq);
        for (int j = 0; j < q_nnz; j++) q_values[j] *= inv_n;
    }

    /* Query structural vector */
    float q_struct[7];
    float q_inv_struct_norm = 0.0f;
    if (q_word_count == 0) {
        memset(q_struct, 0, 7 * sizeof(float));
    } else {
        int qp = 0, qu = 0, qd = 0, qe = 0;
        for (int i = 0; i < qlen; i++) {
            unsigned char c = (unsigned char)query[i];
            unsigned char cf = char_flags[c];
            if (!(cf & CF_SPACE)) {
                qe++;
                if (cf & CF_PUNCT) qp++;
                if (cf & CF_UPPER) qu++;
                if (cf & CF_DIGIT) qd++;
            }
        }
        double avg = q_twlen / q_word_count;
        float sv[7];
        sv[0] = (float)avg;
        sv[1] = (float)(q_twlen_sq / q_word_count - avg * avg);
        sv[2] = (float)q_word_count;
        sv[3] = (float)(q_tvr / q_word_count);
        sv[4] = qe > 0 ? (float)((double)qp / qe) : 0.0f;
        sv[5] = qe > 0 ? (float)((double)qu / qe) : 0.0f;
        sv[6] = qe > 0 ? (float)((double)qd / qe) : 0.0f;
        float mn2 = sv[0], mx2 = sv[0];
        for (int j = 1; j < 7; j++) {
            if (sv[j] < mn2) mn2 = sv[j];
            if (sv[j] > mx2) mx2 = sv[j];
        }
        if (mx2 == mn2) {
            memset(q_struct, 0, 7 * sizeof(float));
        } else {
            float ir = 1.0f / (mx2 - mn2);
            float norm_sq = 0.0f;
            for (int j = 0; j < 7; j++) {
                q_struct[j] = (sv[j] - mn2) * ir;
                norm_sq += q_struct[j] * q_struct[j];
            }
            q_inv_struct_norm = 1.0f / sqrtf(norm_sq);
        }
    }

    /* Semantic scoring (accumulator via inverted index) */
    if (K > sentence_count) K = sentence_count;
    if (K <= 0) _exit(0);

    float *sem_acc = (float *)arena_alloc(sentence_count * sizeof(float));
    memset(sem_acc, 0, sentence_count * sizeof(float));

    if (q_nnz > 0) {
        for (int qi = 0; qi < q_nnz; qi++) {
            int widx = q_indices[qi];
            float qv = q_values[qi];
            if (widx >= inv_cap) continue;
            const PostingList *pl = &inv_index[widx];
            const int * restrict sids = pl->sent_ids;
            const unsigned short * restrict tfs = pl->tfs;
            int cnt = pl->count;
            for (int p = 0; p < cnt; p++)
                sem_acc[sids[p]] += qv * (float)tfs[p];
        }
        for (int i = 0; i < sentence_count; i++)
            sem_acc[i] *= sentences[i].inv_norm;
    }

    /* ---- Scoring + heap with lazy structural cosine ---- */
    double alpha_d = alpha, oma_d = 1.0 - alpha;
    ScoreEntry *heap = (ScoreEntry *)arena_alloc(K * sizeof(ScoreEntry));
    int heap_size = 0;

    int q_struct_zero = (q_inv_struct_norm == 0.0f);

    for (int i = 0; i < sentence_count; i++) {
        double sem_score = (double)sem_acc[i];

        if (heap_size >= K) {
            double max_possible = alpha_d * sem_score + oma_d * 1.0;
            if (max_possible < heap[0].score) continue;
            if (max_possible == heap[0].score && i >= heap[0].index) continue;
        }

        double s_struct = 0.0;
        if (!q_struct_zero && sentences[i].inv_struct_norm != 0.0f) {
            const float *sv = sentences[i].struct_vec;
            float dot = 0.0f;
            for (int j = 0; j < 7; j++)
                dot += q_struct[j] * sv[j];
            s_struct = (double)(dot * q_inv_struct_norm * sentences[i].inv_struct_norm);
        }

        double score = alpha_d * sem_score + oma_d * s_struct;

        if (heap_size < K) {
            heap[heap_size].index = i;
            heap[heap_size].score = score;
            heap_size++;
            int c = heap_size - 1;
            while (c > 0) {
                int p = (c-1)/2;
                if (heap_less(&heap[c], &heap[p])) {
                    ScoreEntry t = heap[c]; heap[c] = heap[p]; heap[p] = t;
                    c = p;
                } else break;
            }
        } else if (score > heap[0].score || (score == heap[0].score && i < heap[0].index)) {
            heap[0].index = i;
            heap[0].score = score;
            heap_down(heap, K, 0);
        }
    }

    qsort(heap, heap_size, sizeof(ScoreEntry), score_cmp);

    /* Output */
    char out_buf[1 << 20];
    int out_pos = 0;
    for (int i = 0; i < heap_size; i++) {
        int idx = heap[i].index;
        const char *s = sentences[idx].orig;
        int slen = sentences[idx].orig_len;
        int start = 0;
        while (start < slen && (char_flags[(unsigned char)s[start]] & CF_SPACE)) start++;
        int end = slen;
        while (end > start && s[end-1] == '\n') end--;
        if (end > start) {
            memcpy(out_buf + out_pos, s + start, end - start);
            out_pos += end - start;
            out_buf[out_pos++] = '\n';
        }
    }
    if (out_pos > 0)
        (void)!write(STDOUT_FILENO, out_buf, out_pos);

    _exit(0);
}
