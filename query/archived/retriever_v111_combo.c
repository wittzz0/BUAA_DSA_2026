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
#include <stdint.h>

/* v111: v110 + prune unused storage + hand-written stdin parsing.
 *
 * Query-first raw scorer + direct cache + small-K path:
 * - parse query before document processing
 * - avoid a global document dictionary
 * - fuse sentence splitting with token scanning
 * - store per-sentence unnormalized query dot directly, no match list
 */

#define STOP_HASH_SIZE   2048u
#define STOP_HASH_MASK   2047u
#define Q_HASH_SIZE      16384u
#define Q_HASH_MASK      16383u
#define LOCAL_HASH_SIZE  16384u
#define LOCAL_HASH_MASK  16383u
#define WORD_CACHE_SIZE  8192u
#define WORD_CACHE_MASK  8191u
#define ARENA_SIZE       (128 * 1024 * 1024)
#define MAX_QUERY_LEN    10000
#define MAX_QUERY_WORDS  8192
#define MAX_SENTENCES    200000

static unsigned char char_flags[256];
static unsigned char lower_table[256];
#define CF_SPACE    1
#define CF_PUNCT    2
#define CF_UPPER    4
#define CF_DIGIT    8
#define CF_VOWEL    16
#define CF_SEP      32
#define CF_SENT_END 64

static char *arena_ptr;
static inline void arena_init(void) {
    arena_ptr = (char *)mmap(NULL, ARENA_SIZE, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
}
static inline void *arena_alloc(size_t s) {
    s = (s + 7) & ~(size_t)7;
    char *p = arena_ptr;
    arena_ptr += s;
    return p;
}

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

static inline unsigned int djb2(const char *s, int len) {
    unsigned int h = 5381;
    for (int i = 0; i < len; i++)
        h = ((h << 5) + h) + (unsigned char)s[i];
    return h;
}

static unsigned int stop_hashes[STOP_HASH_SIZE];
static const char *stop_words[STOP_HASH_SIZE];
static unsigned short stop_lens[STOP_HASH_SIZE];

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
        stop_words[idx] = d + s;
        stop_hashes[idx] = h;
        stop_lens[idx] = (unsigned short)len;
    }
}

static inline int is_stopword(const char *w, int len, unsigned int h) {
    unsigned int idx = h & STOP_HASH_MASK;
    while (stop_words[idx]) {
        if (stop_hashes[idx] == h && stop_lens[idx] == (unsigned short)len &&
            memcmp(stop_words[idx], w, len) == 0)
            return 1;
        idx = (idx + 1) & STOP_HASH_MASK;
    }
    return 0;
}

static inline int lower_equal_src(const char *lower_word, const char *src, int len) {
    for (int i = 0; i < len; i++)
        if ((unsigned char)lower_word[i] != lower_table[(unsigned char)src[i]])
            return 0;
    return 1;
}

static inline int is_stopword_src(const char *src, int len, unsigned int h) {
    unsigned int idx = h & STOP_HASH_MASK;
    while (stop_words[idx]) {
        if (stop_hashes[idx] == h && stop_lens[idx] == (unsigned short)len &&
            lower_equal_src(stop_words[idx], src, len))
            return 1;
        idx = (idx + 1) & STOP_HASH_MASK;
    }
    return 0;
}

typedef struct {
    int orig_off;
    int orig_len;
    float raw_sem;
    float sv[7];
} Sentence;

typedef struct { int index; float score; } ScoreEntry;

static Sentence *sentences;
static int sentence_count;
static const char *g_doc_base;

static char *q_words[MAX_QUERY_WORDS];
static unsigned int q_hashes[MAX_QUERY_WORDS];
static unsigned short q_lens[MAX_QUERY_WORDS];
static unsigned short q_tf[MAX_QUERY_WORDS];
static unsigned char q_seen[MAX_QUERY_WORDS];
static float q_nsq_accum;
static int q_count;
static int q_slots[Q_HASH_SIZE];

static unsigned int local_hashes[LOCAL_HASH_SIZE];
static unsigned short local_lens[LOCAL_HASH_SIZE];
static unsigned short local_tf[LOCAL_HASH_SIZE];
static int local_stamp[LOCAL_HASH_SIZE];
static int local_epoch = 1;

static unsigned short sent_q_tf[MAX_QUERY_WORDS];
static int sent_q_touched[MAX_QUERY_WORDS];

typedef struct {
    unsigned int hash;
    unsigned short len;
    unsigned char valid;
    unsigned char is_stop;
    short qid;
} WordInfo;

static WordInfo word_cache[WORD_CACHE_SIZE];
static float g_q_struct[7];
static float g_q_inv_struct_norm;
static int g_q_struct_zero;

static inline int query_lookup(const char *w, int len, unsigned int h) {
    unsigned int idx = h & Q_HASH_MASK;
    while (q_slots[idx] >= 0) {
        int qi = q_slots[idx];
        if (q_hashes[qi] == h && q_lens[qi] == len && memcmp(q_words[qi], w, len) == 0)
            return qi;
        idx = (idx + 1) & Q_HASH_MASK;
    }
    return -1;
}

static inline int query_lookup_src(const char *src, int len, unsigned int h) {
    unsigned int idx = h & Q_HASH_MASK;
    while (q_slots[idx] >= 0) {
        int qi = q_slots[idx];
        if (q_hashes[qi] == h && q_lens[qi] == len && lower_equal_src(q_words[qi], src, len))
            return qi;
        idx = (idx + 1) & Q_HASH_MASK;
    }
    return -1;
}

static inline int query_insert(const char *w, int len, unsigned int h) {
    unsigned int idx = h & Q_HASH_MASK;
    while (q_slots[idx] >= 0) {
        int qi = q_slots[idx];
        if (q_hashes[qi] == h && q_lens[qi] == len && memcmp(q_words[qi], w, len) == 0)
            return qi;
        idx = (idx + 1) & Q_HASH_MASK;
    }
    int qi = q_count++;
    char *nw = (char *)arena_alloc(len + 1);
    memcpy(nw, w, len);
    nw[len] = '\0';
    q_words[qi] = nw;
    q_hashes[qi] = h;
    q_lens[qi] = (unsigned short)len;
    q_tf[qi] = 0;
    q_slots[idx] = qi;
    return qi;
}

static inline void make_lower_word(char *dst, const char *src, int len) {
    for (int i = 0; i < len; i++)
        dst[i] = (char)lower_table[(unsigned char)src[i]];
    dst[len] = '\0';
}

static inline int word_info(const char *src, int len, unsigned int h, int *qid_out) {
    unsigned int idx = (h ^ ((unsigned int)len * 131u)) & WORD_CACHE_MASK;
    WordInfo *e = &word_cache[idx];
    if (__builtin_expect(e->valid && e->hash == h && e->len == (unsigned short)len, 1)) {
        *qid_out = e->qid;
        return e->is_stop;
    }

    int stop = is_stopword_src(src, len, h);
    int qid = stop ? -1 : query_lookup_src(src, len, h);

    e->hash = h;
    e->len = (unsigned short)len;
    e->is_stop = (unsigned char)stop;
    e->qid = (short)qid;
    e->valid = 1;
    *qid_out = qid;
    return stop;
}

static inline int local_slot_for(int len, unsigned int h) {
    unsigned int idx = h & LOCAL_HASH_MASK;
    while (__builtin_expect(local_stamp[idx] == local_epoch, 0)) {
        if (local_hashes[idx] == h && local_lens[idx] == len)
            return (int)idx;
        idx = (idx + 1) & LOCAL_HASH_MASK;
    }
    local_stamp[idx] = local_epoch;
    local_hashes[idx] = h;
    local_lens[idx] = (unsigned short)len;
    local_tf[idx] = 0;
    return (int)idx;
}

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

static inline float struct_score_for(const Sentence *s) {
    if (g_q_struct_zero) return 0.0f;
    const float *sv = s->sv;
    float mn = sv[0], mx = sv[0];
    for (int j = 1; j < 7; j++) {
        if (sv[j] < mn) mn = sv[j];
        if (sv[j] > mx) mx = sv[j];
    }
    if (mx == mn) return 0.0f;
    float ir = 1.0f / (mx - mn);
    float nsq = 0.0f;
    float dot = 0.0f;
    for (int j = 0; j < 7; j++) {
        float v = (sv[j] - mn) * ir;
        nsq += v * v;
        dot += g_q_struct[j] * v;
    }
    return dot * g_q_inv_struct_norm * (1.0f / sqrtf(nsq));
}

static void parse_query(char *query, int qlen, float q_struct[7],
                        float *q_inv_struct_norm, int *q_word_count_out) {
    char lbuf[256];
    float total_wlen = 0.0f, total_wlen_sq = 0.0f, total_vowel_ratio = 0.0f;
    int word_count = 0;

    for (int i = 0; i < qlen; ) {
        unsigned char c = (unsigned char)query[i];
        if (__builtin_expect(char_flags[c] & CF_SEP, 0)) { i++; continue; }
        int ws = i;
        unsigned int h = 5381;
        int vowels = 0;
        while (i < qlen && !(char_flags[(unsigned char)query[i]] & CF_SEP)) {
            unsigned char lc = lower_table[(unsigned char)query[i]];
            if (i - ws < 255) lbuf[i - ws] = (char)lc;
            h = ((h << 5) + h) + lc;
            vowels += (char_flags[lc] >> 4) & 1;
            i++;
        }
        int wlen = i - ws;
        int blen = wlen < 255 ? wlen : 255;
        lbuf[blen] = '\0';
        if (is_stopword(lbuf, blen, h)) continue;
        total_wlen += (float)blen;
        total_wlen_sq += (float)(blen * blen);
        total_vowel_ratio += (float)vowels / (float)blen;
        word_count++;
        int qi = query_insert(lbuf, blen, h);
        q_tf[qi]++;
    }

    *q_word_count_out = word_count;
    if (word_count == 0) {
        memset(q_struct, 0, 7 * sizeof(float));
        *q_inv_struct_norm = 0.0f;
        return;
    }

    int qp = 0, qu = 0, qd = 0, qe = 0;
    for (int i = 0; i < qlen; i++) {
        unsigned char cf = char_flags[(unsigned char)query[i]];
        if (!(cf & CF_SPACE)) {
            qe++;
            qp += (cf >> 1) & 1;
            qu += (cf >> 2) & 1;
            qd += (cf >> 3) & 1;
        }
    }

    float avg = total_wlen / (float)word_count;
    float sv[7];
    sv[0] = (float)avg;
    sv[1] = total_wlen_sq / (float)word_count - avg * avg;
    sv[2] = (float)word_count;
    sv[3] = total_vowel_ratio / (float)word_count;
    sv[4] = qe > 0 ? (float)((double)qp / qe) : 0.0f;
    sv[5] = qe > 0 ? (float)((double)qu / qe) : 0.0f;
    sv[6] = qe > 0 ? (float)((double)qd / qe) : 0.0f;
    float mn = sv[0], mx = sv[0];
    for (int j = 1; j < 7; j++) {
        if (sv[j] < mn) mn = sv[j];
        if (sv[j] > mx) mx = sv[j];
    }
    if (mx == mn) {
        memset(q_struct, 0, 7 * sizeof(float));
        *q_inv_struct_norm = 0.0f;
    } else {
        float ir = 1.0f / (mx - mn);
        float nsq = 0.0f;
        for (int j = 0; j < 7; j++) {
            q_struct[j] = (sv[j] - mn) * ir;
            nsq += q_struct[j] * q_struct[j];
        }
        *q_inv_struct_norm = 1.0f / sqrtf(nsq);
    }
}

static inline void finish_sentence(const char *text, int len, int local_nsq,
                                   int sent_q_count, int word_count,
                                   float total_wlen, float total_wlen_sq,
                                   float total_vowel_ratio, int s_punct,
                                   int s_upper, int s_digit, int s_eff) {
    int si = sentence_count++;
    sentences[si].orig_off = (int)(text - g_doc_base);
    sentences[si].orig_len = len;
    sentences[si].raw_sem = 0.0f;

    float inv_norm;
    if (local_nsq == 0) {
        inv_norm = 0.0f;
    } else {
        inv_norm = 1.0f / sqrtf((float)local_nsq);
    }

    float raw_dot = 0.0f;
    for (int t = 0; t < sent_q_count; t++) {
        int qid = sent_q_touched[t];
        if (!q_seen[qid]) {
            q_seen[qid] = 1;
            q_nsq_accum += (float)(q_tf[qid] * q_tf[qid]);
        }
        raw_dot += (float)q_tf[qid] * (float)sent_q_tf[qid];
        sent_q_tf[qid] = 0;
    }
    sentences[si].raw_sem = raw_dot * inv_norm;

    float *sv = sentences[si].sv;
    if (word_count == 0) {
        memset(sv, 0, 7 * sizeof(float));
    } else {
        float avg = total_wlen / (float)word_count;
        sv[0] = (float)avg;
        sv[1] = total_wlen_sq / (float)word_count - avg * avg;
        sv[2] = (float)word_count;
        sv[3] = total_vowel_ratio / (float)word_count;
        sv[4] = s_eff > 0 ? (float)((double)s_punct / s_eff) : 0.0f;
        sv[5] = s_eff > 0 ? (float)((double)s_upper / s_eff) : 0.0f;
        sv[6] = s_eff > 0 ? (float)((double)s_digit / s_eff) : 0.0f;
    }
}

static void process_document(const char *doc, int fsize) {
    int start = 0;
    int local_nsq = 0, sent_q_count = 0;
    int word_count = 0;
    float total_wlen = 0.0f, total_wlen_sq = 0.0f, total_vowel_ratio = 0.0f;
    int s_punct = 0, s_upper = 0, s_digit = 0, s_eff = 0;

    local_epoch++;
    for (int i = 0; i < fsize; ) {
        unsigned char c = (unsigned char)doc[i];
        unsigned char cf = char_flags[c];
        if (__builtin_expect(cf & CF_SEP, 0)) {
            if (!(cf & CF_SPACE)) {
                s_eff++;
                s_punct++;
            }
            i++;
            if (cf & CF_SENT_END) {
                finish_sentence(doc + start, i - start, local_nsq, sent_q_count,
                                word_count, total_wlen, total_wlen_sq,
                                total_vowel_ratio, s_punct, s_upper, s_digit, s_eff);
                start = i;
                local_epoch++;
                local_nsq = sent_q_count = word_count = 0;
                total_wlen = total_wlen_sq = total_vowel_ratio = 0.0f;
                s_punct = s_upper = s_digit = s_eff = 0;
            }
            continue;
        }

        int ws = i;
        unsigned int h = 5381;
        int vowels = 0;
        do {
            unsigned char ch = (unsigned char)doc[i];
            unsigned char chf = char_flags[ch];
            unsigned char lc = lower_table[ch];
            s_eff++;
            s_upper += (chf >> 2) & 1;
            s_digit += (chf >> 3) & 1;
            s_punct += (chf >> 1) & 1;
            h = ((h << 5) + h) + lc;
            vowels += (char_flags[lc] >> 4) & 1;
            i++;
        } while (i < fsize && !(char_flags[(unsigned char)doc[i]] & CF_SEP));

        int wlen = i - ws;
        int blen = wlen < 255 ? wlen : 255;
        int qid = -1;
        if (word_info(doc + ws, blen, h, &qid)) continue;

        total_wlen += (float)blen;
        total_wlen_sq += (float)(blen * blen);
        total_vowel_ratio += (float)vowels / (float)blen;
        word_count++;

        int slot = local_slot_for(blen, h);
        int tf = local_tf[slot];
        local_nsq += (tf << 1) + 1;
        local_tf[slot] = (unsigned short)(tf + 1);

        if (__builtin_expect(qid >= 0, 0)) {
            if (sent_q_tf[qid] == 0)
                sent_q_touched[sent_q_count++] = qid;
            sent_q_tf[qid]++;
        }
    }

    if (start < fsize)
        finish_sentence(doc + start, fsize - start, local_nsq, sent_q_count,
                        word_count, total_wlen, total_wlen_sq, total_vowel_ratio,
                        s_punct, s_upper, s_digit, s_eff);
}

int main(void) {
    init_tables();
    arena_init();
    load_stopwords();
    memset(q_slots, 0xff, sizeof(q_slots));

    char query[MAX_QUERY_LEN];
    int qlen = 0;
    double alpha;
    int K;
    {
        char buf[MAX_QUERY_LEN + 128];
        int total = 0, n;
        while ((n = read(STDIN_FILENO, buf + total, sizeof(buf) - total - 1)) > 0) total += n;
        buf[total] = '\0';
        int i = 0;
        while (i < total && buf[i] != '\n') query[qlen++] = buf[i++];
        query[qlen] = '\0';
        if (i < total) i++;
        while (i < total && (buf[i] == ' ' || buf[i] == '\t' || buf[i] == '\r')) i++;
        int sign = 1;
        if (i < total && buf[i] == '-') { sign = -1; i++; }
        double av = 0.0;
        while (i < total && buf[i] >= '0' && buf[i] <= '9')
            av = av * 10.0 + (double)(buf[i++] - '0');
        if (i < total && buf[i] == '.') {
            double scale = 0.1;
            i++;
            while (i < total && buf[i] >= '0' && buf[i] <= '9') {
                av += (double)(buf[i++] - '0') * scale;
                scale *= 0.1;
            }
        }
        alpha = sign < 0 ? -av : av;
        while (i < total && buf[i] != '\n') i++;
        if (i < total) i++;
        while (i < total && (buf[i] == ' ' || buf[i] == '\t' || buf[i] == '\r')) i++;
        K = 0;
        while (i < total && buf[i] >= '0' && buf[i] <= '9')
            K = K * 10 + (buf[i++] - '0');
    }

    float q_struct[7];
    float q_inv_struct_norm = 0.0f;
    int q_word_count = 0;
    parse_query(query, qlen, q_struct, &q_inv_struct_norm, &q_word_count);
    memcpy(g_q_struct, q_struct, sizeof(g_q_struct));
    g_q_inv_struct_norm = q_inv_struct_norm;
    g_q_struct_zero = (q_inv_struct_norm == 0.0f);

    int fd = open("document.txt", O_RDONLY);
    if (fd < 0) _exit(1);
    struct stat st;
    fstat(fd, &st);
    long fsize = st.st_size;
    if (fsize == 0) _exit(0);
    const char *doc = (const char *)mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    g_doc_base = doc;

    sentences = (Sentence *)arena_alloc(MAX_SENTENCES * sizeof(Sentence));
    process_document(doc, (int)fsize);
    float q_inv_norm = q_nsq_accum > 0.0f ? 1.0f / sqrtf(q_nsq_accum) : 0.0f;

    if (K > sentence_count) K = sentence_count;
    if (K <= 0) _exit(0);

    float alpha_f = (float)alpha, oma_f = (float)(1.0 - alpha);
    ScoreEntry *heap = (ScoreEntry *)arena_alloc(K * sizeof(ScoreEntry));
    int heap_size = 0;

    if (K <= 32) {
        for (int si = 0; si < sentence_count; si++) {
            float sem_score = sentences[si].raw_sem * q_inv_norm;

            if (heap_size >= K) {
                float max_possible = alpha_f * sem_score + oma_f;
                if (max_possible < heap[K - 1].score) continue;
                if (max_possible == heap[K - 1].score && si >= heap[K - 1].index) continue;
            }

            float s_struct = struct_score_for(&sentences[si]);
            float score = alpha_f * sem_score + oma_f * s_struct;
            if (heap_size < K) {
                int p = heap_size++;
                while (p > 0 && (score > heap[p - 1].score ||
                       (score == heap[p - 1].score && si < heap[p - 1].index))) {
                    heap[p] = heap[p - 1];
                    p--;
                }
                heap[p].index = si;
                heap[p].score = score;
            } else if (score > heap[K - 1].score ||
                       (score == heap[K - 1].score && si < heap[K - 1].index)) {
                int p = K - 1;
                while (p > 0 && (score > heap[p - 1].score ||
                       (score == heap[p - 1].score && si < heap[p - 1].index))) {
                    heap[p] = heap[p - 1];
                    p--;
                }
                heap[p].index = si;
                heap[p].score = score;
            }
        }
    } else {
        for (int si = 0; si < sentence_count; si++) {
            float sem_score = sentences[si].raw_sem * q_inv_norm;

            if (heap_size >= K) {
                float max_possible = alpha_f * sem_score + oma_f;
                if (max_possible < heap[0].score) continue;
                if (max_possible == heap[0].score && si >= heap[0].index) continue;
            }

            float s_struct = struct_score_for(&sentences[si]);
            float score = alpha_f * sem_score + oma_f * s_struct;
            if (heap_size < K) {
                heap[heap_size].index = si;
                heap[heap_size].score = score;
                heap_size++;
                int c = heap_size - 1;
                while (c > 0) {
                    int p = (c - 1) / 2;
                    if (heap_less(&heap[c], &heap[p])) {
                        ScoreEntry t = heap[c]; heap[c] = heap[p]; heap[p] = t;
                        c = p;
                    } else break;
                }
            } else if (score > heap[0].score || (score == heap[0].score && si < heap[0].index)) {
                heap[0].index = si;
                heap[0].score = score;
                heap_down(heap, K, 0);
            }
        }
    }

    if (K > 32)
        qsort(heap, heap_size, sizeof(ScoreEntry), score_cmp);

    char out_buf[1 << 20];
    int out_pos = 0;
    for (int i = 0; i < heap_size; i++) {
        int idx = heap[i].index;
        const char *s = g_doc_base + sentences[idx].orig_off;
        int slen = sentences[idx].orig_len;
        int stp = 0;
        while (stp < slen && (char_flags[(unsigned char)s[stp]] & CF_SPACE)) stp++;
        int end = slen;
        while (end > stp && s[end - 1] == '\n') end--;
        if (end > stp) {
            memcpy(out_buf + out_pos, s + stp, end - stp);
            out_pos += end - stp;
            out_buf[out_pos++] = '\n';
        }
    }
    if (out_pos > 0)
        (void)!write(STDOUT_FILENO, out_buf, out_pos);
    _exit(0);
}
