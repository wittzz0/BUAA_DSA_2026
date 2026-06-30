#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

/* ============================================================
 * retriever_v6_invpost.c
 * Inverted index with direct posting list construction + lazy structural.
 *
 * Key optimizations vs v5:
 * 1. Build inverted index DIRECTLY during tokenization (no intermediate sparse vecs)
 * 2. Two-phase scoring: only compute structural cosine for touched sentences
 *    or when needed to fill the heap
 * 3. Precompute inv_norm per sentence for O(1) scoring
 * 4. Skip untouched sentences entirely when alpha-weighted structural max
 *    can't beat heap minimum
 * 5. Arena allocator, fread, open-addressing hash, no cleanup
 * ============================================================ */

#define HASH_SIZE      131071
#define STOP_HASH_SIZE 2039
#define ARENA_SIZE     (64 * 1024 * 1024)

/* ---- Character classification ---- */
static unsigned char char_flags[256];
#define CF_SPACE  1
#define CF_PUNCT  2
#define CF_UPPER  4
#define CF_DIGIT  8
#define CF_VOWEL  16
#define CF_SEP    32

static void init_char_flags(void) {
    for (int i = 0; i < 256; i++) {
        char_flags[i] = 0;
        if (i == ' ' || i == '\t' || i == '\n' || i == '\r' || i == '\f' || i == '\v')
            char_flags[i] |= CF_SPACE;
        if ((i >= 33 && i <= 47) || (i >= 58 && i <= 64) ||
            (i >= 91 && i <= 96) || (i >= 123 && i <= 126))
            char_flags[i] |= CF_PUNCT;
        if (i >= 'A' && i <= 'Z') char_flags[i] |= CF_UPPER;
        if (i >= '0' && i <= '9') char_flags[i] |= CF_DIGIT;
        if (i == 'a' || i == 'e' || i == 'i' || i == 'o' || i == 'u')
            char_flags[i] |= CF_VOWEL;
    }
    for (int i = 0; i < 256; i++) {
        if ((char_flags[i] & CF_SPACE) || ((char_flags[i] & CF_PUNCT) && i != '\''))
            char_flags[i] |= CF_SEP;
    }
}

/* ---- Arena ---- */
static char *arena_base, *arena_ptr, *arena_end;

static void arena_init(void) {
    arena_base = (char *)malloc(ARENA_SIZE);
    arena_ptr = arena_base;
    arena_end = arena_base + ARENA_SIZE;
}

static inline void *arena_alloc(size_t size) {
    size = (size + 7) & ~(size_t)7;
    char *p = arena_ptr;
    arena_ptr += size;
    return p;
}

/* ---- Stopwords (open addressing + bloom filter) ---- */
typedef struct { const char *word; unsigned int hash; unsigned short len; } StopEntry;
static StopEntry stop_table[STOP_HASH_SIZE];

/* Bloom filter for fast stopword rejection (256 bytes = 2048 bits) */
static unsigned char stop_bloom[256];

static unsigned int djb2_hash_n(const char *str, int len) {
    unsigned int hash = 5381;
    for (int i = 0; i < len; i++)
        hash = ((hash << 5) + hash) + (unsigned char)str[i];
    return hash;
}

/* FNV-1a hash for bloom filter (must be different from djb2) */
static inline unsigned int fnv1a_n(const char *str, int len) {
    unsigned int h = 2166136261u;
    for (int i = 0; i < len; i++)
        h = (h ^ (unsigned char)str[i]) * 16777619u;
    return h;
}

static void load_stopwords(const char *filename) {
    FILE *f = fopen(filename, "r");
    if (!f) return;
    memset(stop_bloom, 0, sizeof(stop_bloom));
    char buf[256];
    while (fscanf(f, "%255s", buf) == 1) {
        int len = strlen(buf);
        unsigned int h = djb2_hash_n(buf, len);
        unsigned int idx = h % STOP_HASH_SIZE;
        while (stop_table[idx].word) idx = (idx + 1) % STOP_HASH_SIZE;
        char *w = (char *)arena_alloc(len + 1);
        memcpy(w, buf, len + 1);
        stop_table[idx].word = w;
        stop_table[idx].hash = h;
        stop_table[idx].len = (unsigned short)len;
        /* Set bloom filter bits */
        unsigned int b1 = h & 2047;          /* bits from djb2 */
        unsigned int b2 = fnv1a_n(buf, len) & 2047; /* bits from fnv1a */
        stop_bloom[b1 >> 3] |= (1u << (b1 & 7));
        stop_bloom[b2 >> 3] |= (1u << (b2 & 7));
    }
    fclose(f);
}

static inline int is_stopword_n(const char *word, int len, unsigned int h) {
    /* Quick length filter: stopwords are typically short */
    if (len > 10) return 0;

    /* Bloom filter pre-check */
    unsigned int b1 = h & 2047;
    if (!(stop_bloom[b1 >> 3] & (1u << (b1 & 7)))) return 0;
    unsigned int b2 = fnv1a_n(word, len) & 2047;
    if (!(stop_bloom[b2 >> 3] & (1u << (b2 & 7)))) return 0;

    /* Check hash table */
    unsigned int idx = h % STOP_HASH_SIZE;
    while (stop_table[idx].word) {
        if (stop_table[idx].hash == h && stop_table[idx].len == len &&
            memcmp(stop_table[idx].word, word, len) == 0)
            return 1;
        idx = (idx + 1) % STOP_HASH_SIZE;
    }
    return 0;
}

/* ---- Dictionary (open addressing) ---- */
typedef struct { const char *word; unsigned int hash; int index; unsigned short len; } DictEntry;
static DictEntry *dict_table;
static int dict_size = 0;

static void dict_init(void) {
    dict_table = (DictEntry *)arena_alloc(HASH_SIZE * sizeof(DictEntry));
    memset(dict_table, 0, HASH_SIZE * sizeof(DictEntry));
}

static inline int dict_insert(const char *word, int len, unsigned int h) {
    unsigned int idx = h % HASH_SIZE;
    while (dict_table[idx].word) {
        if (dict_table[idx].hash == h && dict_table[idx].len == len &&
            memcmp(dict_table[idx].word, word, len) == 0)
            return dict_table[idx].index;
        idx = (idx + 1) % HASH_SIZE;
    }
    /* Store pointer directly into doc buffer (stable, no copy needed) */
    dict_table[idx].word = word;
    dict_table[idx].hash = h;
    dict_table[idx].index = dict_size;
    dict_table[idx].len = (unsigned short)len;
    return dict_size++;
}

static inline int dict_lookup(const char *word, int len, unsigned int h) {
    unsigned int idx = h % HASH_SIZE;
    while (dict_table[idx].word) {
        if (dict_table[idx].hash == h && dict_table[idx].len == len &&
            memcmp(dict_table[idx].word, word, len) == 0)
            return dict_table[idx].index;
        idx = (idx + 1) % HASH_SIZE;
    }
    return -1;
}

/* ---- Inverted index ---- */
typedef struct {
    int sentence_id;
    float weighted_tf;  /* tf * inv_norm(sentence) */
} Posting;

typedef struct {
    Posting *postings;
    int count;
} PostingList;

/* ---- Sentence info ---- */
typedef struct {
    const char *orig;   /* original casing */
    const char *lower;  /* lowercased version (in doc buffer) */
    int orig_len;
    float inv_norm;     /* 1/sqrt(sum tf^2) for this sentence */
    /* Precomputed char counts from original text */
    int effective_chars;
    int punct_count;
    int upper_count;
    int digit_count;
    /* Structural vector (raw, pre-normalization) - computed during tokenization */
    float struct_raw[7];
} SentInfo;

/* ---- Scoring ---- */
typedef struct { int index; double score; } ScoreEntry;

static inline int heap_less(const ScoreEntry *a, const ScoreEntry *b) {
    if (a->score != b->score) return a->score < b->score;
    return a->index > b->index;
}

static void heap_sift_down(ScoreEntry *heap, int size, int i) {
    while (1) {
        int s = i, l = 2*i+1, r = 2*i+2;
        if (l < size && heap_less(&heap[l], &heap[s])) s = l;
        if (r < size && heap_less(&heap[r], &heap[s])) s = r;
        if (s == i) break;
        ScoreEntry t = heap[i]; heap[i] = heap[s]; heap[s] = t;
        i = s;
    }
}

static void heap_sift_up(ScoreEntry *heap, int i) {
    while (i > 0) {
        int p = (i-1)/2;
        if (heap_less(&heap[i], &heap[p])) {
            ScoreEntry t = heap[i]; heap[i] = heap[p]; heap[p] = t;
            i = p;
        } else break;
    }
}

static int score_compare(const void *a, const void *b) {
    const ScoreEntry *sa = (const ScoreEntry *)a;
    const ScoreEntry *sb = (const ScoreEntry *)b;
    if (sb->score > sa->score) return 1;
    if (sb->score < sa->score) return -1;
    return sa->index - sb->index;
}

/* ---- Output ---- */
static char out_buf[1 << 20];
static int out_pos = 0;

static void flush_out(void) {
    if (out_pos > 0) { fwrite(out_buf, 1, out_pos, stdout); out_pos = 0; }
}

static inline void out_str(const char *s, int len) {
    if (out_pos + len + 1 > (int)sizeof(out_buf)) flush_out();
    memcpy(out_buf + out_pos, s, len);
    out_pos += len;
    out_buf[out_pos++] = '\n';
}

static void minmax_normalize_f(const float *in, float *out) {
    float mn = in[0], mx = in[0];
    for (int i = 1; i < 7; i++) { if (in[i] < mn) mn = in[i]; if (in[i] > mx) mx = in[i]; }
    float range = mx - mn;
    if (range == 0.0f) { memset(out, 0, 7*sizeof(float)); return; }
    float inv = 1.0f / range;
    for (int i = 0; i < 7; i++) out[i] = (in[i] - mn) * inv;
}

static inline float cosine_7f(const float *a, const float *b) {
    float dot = 0, na = 0, nb = 0;
    for (int i = 0; i < 7; i++) { dot += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i]; }
    if (na == 0.0f || nb == 0.0f) return 0.0f;
    return dot / sqrtf(na * nb);
}

/* ---- Main ---- */
int main(void) {
    init_char_flags();
    arena_init();
    load_stopwords("stopList.txt");

    /* Read document using POSIX I/O (faster than stdio) */
    struct stat st;
    stat("document.txt", &st);
    long fsize = st.st_size;
    int fd = open("document.txt", O_RDONLY);
    if (fd < 0) return 1;
    char *doc_orig = (char *)arena_alloc(fsize + 1);
    read(fd, doc_orig, fsize);
    doc_orig[fsize] = '\0';
    close(fd);

    /* Lowercased working copy (will be modified during split) */
    char *doc = (char *)arena_alloc(fsize + 1);

    /* Read query + params (do this early so we can overlap with processing) */
    char query[10000];
    double alpha;
    int K;
    fgets(query, sizeof(query), stdin);
    int qlen = strlen(query);
    if (qlen > 0 && query[qlen-1] == '\n') query[--qlen] = '\0';
    scanf("%lf", &alpha);
    scanf("%d", &K);

    /* Single pass: lowercase doc + split sentences + count char features */
    int max_sentences = (int)(fsize / 20) + 2; /* rough estimate */
    SentInfo *sents = (SentInfo *)arena_alloc(max_sentences * sizeof(SentInfo));
    int sent_count = 0;

    {
        int start = 0;
        int ec = 0, pc = 0, uc = 0, dc = 0;
        for (int i = 0; i < (int)fsize; i++) {
            unsigned char oc = doc_orig[i]; /* original char */
            unsigned char lc = (oc >= 'A' && oc <= 'Z') ? oc + 32 : oc;
            doc[i] = lc; /* lowercase in-place */

            if (lc == '.' || lc == '?' || lc == '!' || lc == '\n') {
                /* Count delimiter's contribution */
                if (!(char_flags[oc] & CF_SPACE)) {
                    ec++;
                    if (char_flags[oc] & CF_PUNCT) pc++;
                    /* oc is '.', '?', '!' - not upper, not digit */
                }
                doc[i] = '\0';
                int len = i - start + 1;
                if (len > 0) {
                    if (sent_count >= max_sentences) {
                        max_sentences *= 2;
                        SentInfo *ns = (SentInfo *)arena_alloc(max_sentences * sizeof(SentInfo));
                        memcpy(ns, sents, sent_count * sizeof(SentInfo));
                        sents = ns;
                    }
                    SentInfo *s = &sents[sent_count];
                    s->orig = doc_orig + start;
                    s->lower = doc + start;
                    s->orig_len = len;
                    s->inv_norm = 0.0f;
                    s->effective_chars = ec;
                    s->punct_count = pc;
                    s->upper_count = uc;
                    s->digit_count = dc;
                    sent_count++;
                }
                start = i + 1;
                ec = 0; pc = 0; uc = 0; dc = 0;
            } else {
                if (!(char_flags[oc] & CF_SPACE)) {
                    ec++;
                    if (char_flags[oc] & CF_PUNCT) pc++;
                    if (char_flags[oc] & CF_UPPER) uc++;
                    if (char_flags[oc] & CF_DIGIT) dc++;
                }
            }
        }
        if (start < (int)fsize) {
            doc[fsize] = '\0'; /* ensure last sentence is terminated */
            if (sent_count >= max_sentences) {
                max_sentences *= 2;
                SentInfo *ns = (SentInfo *)arena_alloc(max_sentences * sizeof(SentInfo));
                memcpy(ns, sents, sent_count * sizeof(SentInfo));
                sents = ns;
            }
            SentInfo *s = &sents[sent_count];
            s->orig = doc_orig + start;
            s->lower = doc + start;
            s->orig_len = (int)fsize - start;
            s->inv_norm = 0.0f;
            s->effective_chars = ec;
            s->punct_count = pc;
            s->upper_count = uc;
            s->digit_count = dc;
            sent_count++;
        }
    }

    /* Initialize dictionary */
    dict_init();

    /* ---- Tokenize all sentences, build dictionary, compute structural vecs,
     *      and record (word_id, sentence_id) pairs for inverted index ---- */

    /* We need to accumulate TF per (sentence, word) to compute norms.
     * Strategy: for each sentence, count term frequencies using a small temp buffer.
     * After processing all sentences, we'll build posting lists. */

    /* Temp buffers */
    char lower_buf[256];

    /* For building inverted index: store (word_id, sent_id, tf) triples. */
    typedef struct { int word_id; int sent_id; unsigned short tf; } PostEntry;

    int post_cap = sent_count * 20;
    PostEntry *all_posts = (PostEntry *)arena_alloc(post_cap * sizeof(PostEntry));
    int post_count = 0;

    /* Temp buffer for dict indices per sentence */
    int tmp_cap = 4096;
    int *tmp_indices = (int *)arena_alloc(tmp_cap * sizeof(int));

    for (int si = 0; si < sent_count; si++) {
        const char *lower = sents[si].lower;
        int len = sents[si].orig_len;
        int word_count = 0, idx_count = 0;
        int i = 0;

        /* Structural: accumulate incrementally */
        double total_len = 0, total_len_sq = 0, total_vr = 0;

        while (i < len) {
            unsigned char c = lower[i];
            if (c == '\0' || (char_flags[c] & CF_SEP)) { i++; continue; }

            /* Combined: find word end + compute hash + count vowels in ONE pass */
            const char *word_ptr = lower + i;
            unsigned int h = 5381;
            int vowels = 0;
            int wlen = 0;
            do {
                unsigned char ch = lower[i];
                h = ((h << 5) + h) + ch;
                vowels += (char_flags[ch] >> 4) & 1; /* CF_VOWEL = 16, bit 4 */
                wlen++;
                i++;
            } while (i < len && lower[i] != '\0' && !(char_flags[(unsigned char)lower[i]] & CF_SEP));

            if (wlen > 255) wlen = 255; /* cap for safety */

            if (is_stopword_n(word_ptr, wlen, h)) continue;

            /* Accumulate structural features incrementally */
            total_len += wlen;
            total_len_sq += (double)wlen * wlen;
            total_vr += (double)vowels / wlen;
            word_count++;

            int dict_idx = dict_insert(word_ptr, wlen, h);

            if (idx_count >= tmp_cap) {
                tmp_cap *= 2;
                int *nt = (int *)arena_alloc(tmp_cap * sizeof(int));
                memcpy(nt, tmp_indices, idx_count * sizeof(int));
                tmp_indices = nt;
            }
            tmp_indices[idx_count++] = dict_idx;
        }

        /* Compute structural vector from accumulated values + precomputed char counts */
        if (word_count == 0) {
            memset(sents[si].struct_raw, 0, 7 * sizeof(float));
        } else {
            double n = (double)word_count;
            double avg = total_len / n;
            int ec = sents[si].effective_chars;
            sents[si].struct_raw[0] = (float)avg;
            sents[si].struct_raw[1] = (float)(total_len_sq / n - avg * avg);
            sents[si].struct_raw[2] = (float)n;
            sents[si].struct_raw[3] = (float)(total_vr / n);
            sents[si].struct_raw[4] = ec > 0 ? (float)((double)sents[si].punct_count / ec) : 0.0f;
            sents[si].struct_raw[5] = ec > 0 ? (float)((double)sents[si].upper_count / ec) : 0.0f;
            sents[si].struct_raw[6] = ec > 0 ? (float)((double)sents[si].digit_count / ec) : 0.0f;
        }

        /* Build sorted unique TF list + compute norm */
        if (idx_count == 0) {
            sents[si].inv_norm = 0.0f;
            continue;
        }

        /* Sort indices (insertion sort for small, qsort for large) */
        if (idx_count <= 32) {
            for (int a = 1; a < idx_count; a++) {
                int key = tmp_indices[a], b = a - 1;
                while (b >= 0 && tmp_indices[b] > key) { tmp_indices[b+1] = tmp_indices[b]; b--; }
                tmp_indices[b+1] = key;
            }
        } else {
            extern int int_cmp(const void *, const void *);
            qsort(tmp_indices, idx_count, sizeof(int), int_cmp);
        }

        /* Deduplicate and compute norm + record postings */
        float norm_sq = 0.0f;
        int a = 0;
        while (a < idx_count) {
            int cur = tmp_indices[a], tf = 0;
            while (a < idx_count && tmp_indices[a] == cur) { tf++; a++; }
            norm_sq += (float)tf * tf;

            /* Record posting */
            if (post_count >= post_cap) {
                post_cap *= 2;
                PostEntry *np = (PostEntry *)arena_alloc(post_cap * sizeof(PostEntry));
                memcpy(np, all_posts, post_count * sizeof(PostEntry));
                all_posts = np;
            }
            all_posts[post_count].word_id = cur;
            all_posts[post_count].sent_id = si;
            all_posts[post_count].tf = (unsigned short)tf;
            post_count++;
        }

        sents[si].inv_norm = 1.0f / sqrtf(norm_sq);
    }

    /* ---- Build inverted index from collected postings ---- */
    /* Count postings per word */
    int *word_post_count = (int *)arena_alloc(dict_size * sizeof(int));
    memset(word_post_count, 0, dict_size * sizeof(int));
    for (int p = 0; p < post_count; p++)
        word_post_count[all_posts[p].word_id]++;

    /* Allocate posting lists */
    PostingList *inv_index = (PostingList *)arena_alloc(dict_size * sizeof(PostingList));
    for (int w = 0; w < dict_size; w++) {
        int cnt = word_post_count[w];
        if (cnt > 0) {
            inv_index[w].postings = (Posting *)arena_alloc(cnt * sizeof(Posting));
            inv_index[w].count = 0;
        } else {
            inv_index[w].postings = NULL;
            inv_index[w].count = 0;
        }
    }

    /* Fill posting lists (pre-multiply tf * inv_norm) */
    for (int p = 0; p < post_count; p++) {
        int wid = all_posts[p].word_id;
        int sid = all_posts[p].sent_id;
        PostingList *pl = &inv_index[wid];
        Posting *pp = &pl->postings[pl->count++];
        pp->sentence_id = sid;
        pp->weighted_tf = (float)all_posts[p].tf * sents[sid].inv_norm;
    }

    /* ---- Process query ---- */
    int q_word_count = 0, q_idx_count = 0;
    double q_total_len = 0, q_total_len_sq = 0, q_total_vr = 0;
    {
        const char *text = query;
        int len = qlen, i = 0;
        while (i < len) {
            unsigned char c = text[i];
            if (char_flags[c] & CF_SEP) { i++; continue; }
            int start = i;
            while (i < len && !(char_flags[(unsigned char)text[i]] & CF_SEP)) i++;
            int wlen = i - start;
            if (wlen <= 0) continue;

            int blen = wlen < 255 ? wlen : 255;
            for (int j = 0; j < blen; j++) {
                unsigned char ch = text[start + j];
                lower_buf[j] = (ch >= 'A' && ch <= 'Z') ? ch + 32 : ch;
            }
            lower_buf[blen] = '\0';

            unsigned int h = djb2_hash_n(lower_buf, blen);
            if (is_stopword_n(lower_buf, blen, h)) continue;

            int vowels = 0;
            for (int j = 0; j < blen; j++)
                if (char_flags[(unsigned char)lower_buf[j]] & CF_VOWEL) vowels++;

            q_total_len += blen;
            q_total_len_sq += (double)blen * blen;
            q_total_vr += (double)vowels / blen;
            q_word_count++;

            int dict_idx = dict_lookup(lower_buf, blen, h);
            if (dict_idx >= 0) {
                if (q_idx_count >= tmp_cap) {
                    tmp_cap *= 2;
                    int *nt = (int *)arena_alloc(tmp_cap * sizeof(int));
                    memcpy(nt, tmp_indices, q_idx_count * sizeof(int));
                    tmp_indices = nt;
                }
                tmp_indices[q_idx_count++] = dict_idx;
            }
        }
    }

    /* Build query sparse vector (normalized) */
    int *q_indices = NULL;
    float *q_values = NULL;
    int q_nnz = 0;

    if (q_idx_count > 0) {
        if (q_idx_count <= 32) {
            for (int a = 1; a < q_idx_count; a++) {
                int key = tmp_indices[a], b = a - 1;
                while (b >= 0 && tmp_indices[b] > key) { tmp_indices[b+1] = tmp_indices[b]; b--; }
                tmp_indices[b+1] = key;
            }
        } else {
            extern int int_cmp(const void *, const void *);
            qsort(tmp_indices, q_idx_count, sizeof(int), int_cmp);
        }

        int nnz = 1;
        for (int a = 1; a < q_idx_count; a++)
            if (tmp_indices[a] != tmp_indices[a-1]) nnz++;

        q_indices = (int *)arena_alloc(nnz * sizeof(int));
        q_values = (float *)arena_alloc(nnz * sizeof(float));

        int k = 0, a = 0;
        while (a < q_idx_count) {
            int cur = tmp_indices[a], tf = 0;
            while (a < q_idx_count && tmp_indices[a] == cur) { tf++; a++; }
            q_indices[k] = cur;
            q_values[k] = (float)tf;
            k++;
        }
        q_nnz = nnz;

        float norm_sq = 0.0f;
        for (int j = 0; j < q_nnz; j++) norm_sq += q_values[j] * q_values[j];
        float inv_norm = 1.0f / sqrtf(norm_sq);
        for (int j = 0; j < q_nnz; j++) q_values[j] *= inv_norm;
    }

    /* Query structural vector */
    float q_struct_raw[7], q_struct_norm[7];
    if (q_word_count == 0) {
        memset(q_struct_raw, 0, sizeof(q_struct_raw));
    } else {
        double qn = (double)q_word_count;
        double qavg = q_total_len / qn;
        q_struct_raw[0] = (float)qavg;
        q_struct_raw[1] = (float)(q_total_len_sq / qn - qavg * qavg);
        q_struct_raw[2] = (float)qn;
        q_struct_raw[3] = (float)(q_total_vr / qn);
        /* Compute punct/upper/digit from query text */
        int qec = 0, qpc = 0, quc = 0, qdc = 0;
        for (int i = 0; i < qlen; i++) {
            unsigned char c = query[i];
            if (!(char_flags[c] & CF_SPACE)) {
                qec++;
                if (char_flags[c] & CF_PUNCT) qpc++;
                if (char_flags[c] & CF_UPPER) quc++;
                if (char_flags[c] & CF_DIGIT) qdc++;
            }
        }
        q_struct_raw[4] = qec > 0 ? (float)((double)qpc / qec) : 0.0f;
        q_struct_raw[5] = qec > 0 ? (float)((double)quc / qec) : 0.0f;
        q_struct_raw[6] = qec > 0 ? (float)((double)qdc / qec) : 0.0f;
    }
    minmax_normalize_f(q_struct_raw, q_struct_norm);

    /* ---- Scoring ---- */
    if (K > sent_count) K = sent_count;
    if (K <= 0) { flush_out(); return 0; }

    double one_minus_alpha = 1.0 - alpha;
    ScoreEntry *heap = (ScoreEntry *)arena_alloc(K * sizeof(ScoreEntry));
    int heap_size = 0;

    if (q_nnz == 0 || alpha == 0.0) {
        /* Only structural scores */
        for (int i = 0; i < sent_count; i++) {
            float sn[7];
            minmax_normalize_f(sents[i].struct_raw, sn);
            double score = one_minus_alpha * (double)cosine_7f(q_struct_norm, sn);
            if (heap_size < K) {
                heap[heap_size].index = i;
                heap[heap_size].score = score;
                heap_size++;
                heap_sift_up(heap, heap_size - 1);
            } else if (score > heap[0].score || (score == heap[0].score && i < heap[0].index)) {
                heap[0].index = i;
                heap[0].score = score;
                heap_sift_down(heap, heap_size, 0);
            }
        }
    } else {
        /* Inverted index scoring with two-phase approach */
        float *sem_accum = (float *)arena_alloc(sent_count * sizeof(float));
        memset(sem_accum, 0, sent_count * sizeof(float));

        /* Track touched sentences */
        int *touched = (int *)arena_alloc(sent_count * sizeof(int));
        int touched_count = 0;
        unsigned char *is_touched = (unsigned char *)arena_alloc(sent_count);
        memset(is_touched, 0, sent_count);

        /* Accumulate semantic scores via posting lists */
        for (int qi = 0; qi < q_nnz; qi++) {
            int wid = q_indices[qi];
            float qv = q_values[qi];
            const PostingList *pl = &inv_index[wid];
            for (int p = 0; p < pl->count; p++) {
                int sid = pl->postings[p].sentence_id;
                sem_accum[sid] += qv * pl->postings[p].weighted_tf;
                if (!is_touched[sid]) {
                    is_touched[sid] = 1;
                    touched[touched_count++] = sid;
                }
            }
        }

        /* Phase 1: Score touched sentences (have nonzero semantic) */
        for (int t = 0; t < touched_count; t++) {
            int i = touched[t];
            float sn[7];
            minmax_normalize_f(sents[i].struct_raw, sn);
            double score = alpha * (double)sem_accum[i] +
                           one_minus_alpha * (double)cosine_7f(q_struct_norm, sn);

            if (heap_size < K) {
                heap[heap_size].index = i;
                heap[heap_size].score = score;
                heap_size++;
                heap_sift_up(heap, heap_size - 1);
            } else if (score > heap[0].score || (score == heap[0].score && i < heap[0].index)) {
                heap[0].index = i;
                heap[0].score = score;
                heap_sift_down(heap, heap_size, 0);
            }
        }

        /* Phase 2: Untouched sentences (semantic=0, max score = one_minus_alpha * 1.0) */
        double max_untouched = one_minus_alpha;
        if (heap_size < K || max_untouched > heap[0].score ||
            (max_untouched == heap[0].score)) {
            for (int i = 0; i < sent_count; i++) {
                if (is_touched[i]) continue;
                float sn[7];
                minmax_normalize_f(sents[i].struct_raw, sn);
                double score = one_minus_alpha * (double)cosine_7f(q_struct_norm, sn);

                /* Early exit: once heap is full and this score can't compete */
                if (heap_size >= K && score < heap[0].score) continue;
                if (heap_size >= K && score == heap[0].score && i >= heap[0].index) continue;

                if (heap_size < K) {
                    heap[heap_size].index = i;
                    heap[heap_size].score = score;
                    heap_size++;
                    heap_sift_up(heap, heap_size - 1);
                } else {
                    heap[0].index = i;
                    heap[0].score = score;
                    heap_sift_down(heap, heap_size, 0);
                }
            }
        }
    }

    /* Sort results */
    qsort(heap, heap_size, sizeof(ScoreEntry), score_compare);

    /* Output */
    for (int i = 0; i < heap_size; i++) {
        int idx = heap[i].index;
        const char *s = sents[idx].orig;
        int slen = sents[idx].orig_len;
        int start = 0;
        while (start < slen && (char_flags[(unsigned char)s[start]] & CF_SPACE)) start++;
        int end = slen;
        while (end > start && s[end-1] == '\0') end--;
        if (end > start) out_str(s + start, end - start);
    }
    flush_out();
    return 0;
}

int int_cmp(const void *a, const void *b) {
    return *(const int *)a - *(const int *)b;
}
