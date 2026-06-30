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

/* v79: v78 + compact 1-based query slots, no q_slots memset.
 *
 * Query-first raw scorer + direct cache + small-K path:
 * - parse query before document processing
 * - avoid a global document dictionary
 * - fuse sentence splitting with token scanning
 * - build per-sentence TF hash only for sentences that hit query terms
 * - store per-sentence unnormalized query dot directly, no match list
 */

#define HASH_SIZE        131072u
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
#define LOCAL_WORD_BUF   (1 << 20)
#define SENT_WORD_CAP    65536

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

typedef struct {
    const char *orig;
    int orig_len;
    float inv_norm;
    float raw_sem;
    float sv[7];
} Sentence;

typedef struct { int index; double score; } ScoreEntry;

static Sentence *sentences;
static int sentence_count;

static char *q_words[MAX_QUERY_WORDS];
static unsigned int q_hashes[MAX_QUERY_WORDS];
static unsigned short q_lens[MAX_QUERY_WORDS];
static unsigned short q_tf[MAX_QUERY_WORDS];
static unsigned char q_seen[MAX_QUERY_WORDS];
static float q_values[MAX_QUERY_WORDS];
static int q_count;
static unsigned short q_slots[Q_HASH_SIZE];

static unsigned int local_hashes[LOCAL_HASH_SIZE];
static unsigned short local_lens[LOCAL_HASH_SIZE];
static unsigned short local_tf[LOCAL_HASH_SIZE];
static int local_offsets[LOCAL_HASH_SIZE];
static int local_stamp[LOCAL_HASH_SIZE];
static int local_slots[LOCAL_HASH_SIZE];
static char local_words[LOCAL_WORD_BUF];
static int local_epoch = 1;

static unsigned short sent_q_tf[MAX_QUERY_WORDS];
static int sent_q_touched[MAX_QUERY_WORDS];
static unsigned int sent_word_hashes[SENT_WORD_CAP];
static unsigned short sent_word_lens[SENT_WORD_CAP];

typedef struct {
    unsigned int hash;
    unsigned short len;
    unsigned char first;
    unsigned char last;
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
    while (q_slots[idx]) {
        int qi = (int)q_slots[idx] - 1;
        if (q_hashes[qi] == h && q_lens[qi] == len && memcmp(q_words[qi], w, len) == 0)
            return qi;
        idx = (idx + 1) & Q_HASH_MASK;
    }
    return -1;
}

static inline int query_insert(const char *w, int len, unsigned int h) {
    unsigned int idx = h & Q_HASH_MASK;
    while (q_slots[idx]) {
        int qi = (int)q_slots[idx] - 1;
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
    q_slots[idx] = (unsigned short)(qi + 1);
    return qi;
}

static inline void make_lower_word(char *dst, const char *src, int len) {
    for (int i = 0; i < len; i++)
        dst[i] = (char)lower_table[(unsigned char)src[i]];
    dst[len] = '\0';
}

static inline int word_info(const char *src, int len, unsigned int h,
                            unsigned char first, unsigned char last, int *qid_out) {
    unsigned int idx = (h ^ ((unsigned int)len * 131u) ^
                       ((unsigned int)first << 5) ^ (unsigned int)last) & WORD_CACHE_MASK;
    WordInfo *e = &word_cache[idx];
    if (e->valid && e->hash == h && e->len == (unsigned short)len &&
        e->first == first && e->last == last) {
        *qid_out = e->qid;
        return e->is_stop;
    }

    char lbuf[256];
    make_lower_word(lbuf, src, len);
    int stop = is_stopword(lbuf, len, h);
    int qid = stop ? -1 : query_lookup(lbuf, len, h);

    e->hash = h;
    e->len = (unsigned short)len;
    e->first = first;
    e->last = last;
    e->is_stop = (unsigned char)stop;
    e->qid = (short)qid;
    e->valid = 1;
    *qid_out = qid;
    return stop;
}

static inline int local_slot_for(const char *w, int len, unsigned int h,
                                 int *local_count, int *word_pos) {
    (void)w;
    (void)word_pos;
    unsigned int idx = h & LOCAL_HASH_MASK;
    while (local_stamp[idx] == local_epoch) {
        if (local_hashes[idx] == h && local_lens[idx] == len)
            return (int)idx;
        idx = (idx + 1) & LOCAL_HASH_MASK;
    }
    local_stamp[idx] = local_epoch;
    local_hashes[idx] = h;
    local_lens[idx] = (unsigned short)len;
    local_tf[idx] = 0;
    local_slots[(*local_count)++] = (int)idx;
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
    double total_wlen = 0, total_wlen_sq = 0, total_vowel_ratio = 0;
    int word_count = 0;

    for (int i = 0; i < qlen; ) {
        unsigned char c = (unsigned char)query[i];
        if (char_flags[c] & CF_SEP) { i++; continue; }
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
        total_wlen += blen;
        total_wlen_sq += (double)blen * blen;
        total_vowel_ratio += (double)vowels / blen;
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

    double avg = total_wlen / word_count;
    float sv[7];
    sv[0] = (float)avg;
    sv[1] = (float)(total_wlen_sq / word_count - avg * avg);
    sv[2] = (float)word_count;
    sv[3] = (float)(total_vowel_ratio / word_count);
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

static inline void finish_sentence(const char *text, int len, int local_count,
                                   int norm_mode, int sent_word_count,
                                   int sent_q_count, int word_count,
                                   double total_wlen, double total_wlen_sq,
                                   double total_vowel_ratio, int s_punct,
                                   int s_upper, int s_digit, int s_eff) {
    int si = sentence_count++;
    sentences[si].orig = text;
    sentences[si].orig_len = len;
    sentences[si].raw_sem = 0.0f;

    float raw_dot = 0.0f;
    for (int t = 0; t < sent_q_count; t++) {
        int qid = sent_q_touched[t];
        q_seen[qid] = 1;
        raw_dot += (float)q_tf[qid] * (float)sent_q_tf[qid];
        sent_q_tf[qid] = 0;
    }

    if (raw_dot == 0.0f) {
        sentences[si].inv_norm = 0.0f;
        sentences[si].raw_sem = 0.0f;
    } else {
        if (!norm_mode) {
            local_count = 0;
            for (int t = 0; t < sent_word_count; t++) {
                int slot = local_slot_for(NULL, sent_word_lens[t], sent_word_hashes[t],
                                          &local_count, &(int){0});
                local_tf[slot]++;
            }
        }
        float nsq = 0.0f;
        for (int t = 0; t < local_count; t++) {
            int slot = local_slots[t];
            int tf = local_tf[slot];
            nsq += (float)(tf * tf);
        }
        sentences[si].inv_norm = 1.0f / sqrtf(nsq);
        sentences[si].raw_sem = raw_dot * sentences[si].inv_norm;
    }

    float *sv = sentences[si].sv;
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
}

static void process_document(const char *doc, int fsize) {
    int start = 0;
    int local_count = 0, word_pos = 0, sent_q_count = 0;
    int norm_mode = 0, sent_word_count = 0;
    int word_count = 0;
    double total_wlen = 0, total_wlen_sq = 0, total_vowel_ratio = 0;
    int s_punct = 0, s_upper = 0, s_digit = 0, s_eff = 0;

    local_epoch++;
    for (int i = 0; i < fsize; ) {
        unsigned char c = (unsigned char)doc[i];
        unsigned char cf = char_flags[c];
        if (cf & CF_SEP) {
            if (!(cf & CF_SPACE)) {
                s_eff++;
                s_punct++;
            }
            i++;
            if (cf & CF_SENT_END) {
                finish_sentence(doc + start, i - start, local_count, norm_mode,
                                sent_word_count, sent_q_count, word_count, total_wlen, total_wlen_sq,
                                total_vowel_ratio, s_punct, s_upper, s_digit, s_eff);
                start = i;
                local_epoch++;
                local_count = word_pos = sent_q_count = word_count = 0;
                norm_mode = sent_word_count = 0;
                total_wlen = total_wlen_sq = total_vowel_ratio = 0.0;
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
        unsigned char first = lower_table[(unsigned char)doc[ws]];
        unsigned char last = lower_table[(unsigned char)doc[ws + blen - 1]];
        int qid = -1;
        if (word_info(doc + ws, blen, h, first, last, &qid)) continue;

        total_wlen += blen;
        total_wlen_sq += (double)blen * blen;
        total_vowel_ratio += (double)vowels / blen;
        word_count++;

        if (!norm_mode) {
            if (sent_word_count < SENT_WORD_CAP) {
                sent_word_hashes[sent_word_count] = h;
                sent_word_lens[sent_word_count] = (unsigned short)blen;
                sent_word_count++;
            } else {
                norm_mode = 1;
                local_count = 0;
                for (int t = 0; t < sent_word_count; t++) {
                    int slot = local_slot_for(NULL, sent_word_lens[t], sent_word_hashes[t],
                                              &local_count, &word_pos);
                    local_tf[slot]++;
                }
                int slot = local_slot_for(NULL, blen, h, &local_count, &word_pos);
                local_tf[slot]++;
            }
        } else {
            int slot = local_slot_for(NULL, blen, h, &local_count, &word_pos);
            local_tf[slot]++;
        }

        if (qid >= 0) {
            if (sent_q_tf[qid] == 0)
                sent_q_touched[sent_q_count++] = qid;
            sent_q_tf[qid]++;
        }
    }

    if (start < fsize)
        finish_sentence(doc + start, fsize - start, local_count, norm_mode,
                        sent_word_count, sent_q_count, word_count,
                        total_wlen, total_wlen_sq, total_vowel_ratio,
                        s_punct, s_upper, s_digit, s_eff);
}

int main(void) {
    init_tables();
    arena_init();
    load_stopwords();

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
        alpha = strtod(buf + i, NULL);
        while (i < total && buf[i] != '\n') i++;
        if (i < total) i++;
        K = (int)strtol(buf + i, NULL, 10);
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

    sentences = (Sentence *)arena_alloc(MAX_SENTENCES * sizeof(Sentence));
    process_document(doc, (int)fsize);
    float q_nsq = 0.0f;
    for (int qi = 0; qi < q_count; qi++)
        if (q_seen[qi])
            q_nsq += (float)(q_tf[qi] * q_tf[qi]);
    float q_inv_norm = q_nsq > 0.0f ? 1.0f / sqrtf(q_nsq) : 0.0f;

    if (K > sentence_count) K = sentence_count;
    if (K <= 0) _exit(0);

    double alpha_d = alpha, oma_d = 1.0 - alpha;
    ScoreEntry *heap = (ScoreEntry *)arena_alloc(K * sizeof(ScoreEntry));
    int heap_size = 0;

    if (K <= 32) {
        for (int si = 0; si < sentence_count; si++) {
            double sem_score = (double)(sentences[si].raw_sem * q_inv_norm);

            if (heap_size >= K) {
                double max_possible = alpha_d * sem_score + oma_d * 1.0;
                if (max_possible < heap[K - 1].score) continue;
                if (max_possible == heap[K - 1].score && si >= heap[K - 1].index) continue;
            }

            double s_struct = (double)struct_score_for(&sentences[si]);
            double score = alpha_d * sem_score + oma_d * s_struct;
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
            double sem_score = (double)(sentences[si].raw_sem * q_inv_norm);

            if (heap_size >= K) {
                double max_possible = alpha_d * sem_score + oma_d * 1.0;
                if (max_possible < heap[0].score) continue;
                if (max_possible == heap[0].score && si >= heap[0].index) continue;
            }

            double s_struct = (double)struct_score_for(&sentences[si]);
            double score = alpha_d * sem_score + oma_d * s_struct;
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
        const char *s = sentences[idx].orig;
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
