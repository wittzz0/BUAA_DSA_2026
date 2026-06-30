#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ========== Configuration ========== */
#define HASH_SIZE 100003
#define STOP_HASH_SIZE 1009
#define POOL_BLOCK_SIZE 4096
#define STR_POOL_SIZE (1 << 20)
#define INVERTED_BLOCK 64

/* ========== Character classification table ========== */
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

/* ========== String pool (single growing buffer, never freed) ========== */
static char *str_pool_buf = NULL;
static int str_pool_used = 0;
static int str_pool_cap = 0;

static char *str_pool_alloc(int len) {
    int need = len + 1;
    if (str_pool_used + need > str_pool_cap) {
        int new_cap = str_pool_cap == 0 ? STR_POOL_SIZE : str_pool_cap * 2;
        if (new_cap < str_pool_used + need) new_cap = str_pool_used + need;
        str_pool_buf = (char *)realloc(str_pool_buf, new_cap);
        str_pool_cap = new_cap;
    }
    char *p = str_pool_buf + str_pool_used;
    str_pool_used += need;
    return p;
}

/* ========== Dictionary hash table (chaining with pool allocator) ========== */
typedef struct HashEntry {
    char *word;
    int index;
    struct HashEntry *next;
} HashEntry;

static HashEntry *hash_table[HASH_SIZE];

typedef struct PoolBlock {
    HashEntry entries[POOL_BLOCK_SIZE];
    struct PoolBlock *next;
} PoolBlock;
static PoolBlock *pool_head = NULL;
static int pool_used = POOL_BLOCK_SIZE;

static HashEntry *alloc_entry(void) {
    if (pool_used >= POOL_BLOCK_SIZE) {
        PoolBlock *b = (PoolBlock *)malloc(sizeof(PoolBlock));
        b->next = pool_head;
        pool_head = b;
        pool_used = 0;
    }
    return &pool_head->entries[pool_used++];
}

static int dict_size = 0;

static unsigned int djb2_hash(const char *str) {
    unsigned int hash = 5381;
    while (*str)
        hash = ((hash << 5) + hash) + (unsigned char)*str++;
    return hash % HASH_SIZE;
}

static int dict_insert(const char *word, int len) {
    unsigned int h = djb2_hash(word);
    HashEntry *e = hash_table[h];
    while (e) {
        if (strcmp(e->word, word) == 0) return e->index;
        e = e->next;
    }
    char *w = str_pool_alloc(len);
    memcpy(w, word, len + 1);
    HashEntry *ne = alloc_entry();
    ne->word = w;
    ne->index = dict_size;
    ne->next = hash_table[h];
    hash_table[h] = ne;
    return dict_size++;
}

static int dict_lookup(const char *word) {
    unsigned int h = djb2_hash(word);
    HashEntry *e = hash_table[h];
    while (e) {
        if (strcmp(e->word, word) == 0) return e->index;
        e = e->next;
    }
    return -1;
}

/* ========== Stopword hash table (open addressing) ========== */
static char *stop_table[STOP_HASH_SIZE];

static void load_stopwords(const char *filename) {
    FILE *f = fopen(filename, "r");
    if (!f) return;
    char buf[256];
    while (fscanf(f, "%255s", buf) == 1) {
        unsigned int h = djb2_hash(buf) % STOP_HASH_SIZE;
        while (stop_table[h]) h = (h + 1) % STOP_HASH_SIZE;
        int len = strlen(buf);
        char *w = str_pool_alloc(len);
        memcpy(w, buf, len + 1);
        stop_table[h] = w;
    }
    fclose(f);
}

static int is_stopword(const char *word) {
    unsigned int h = djb2_hash(word) % STOP_HASH_SIZE;
    while (stop_table[h]) {
        if (strcmp(stop_table[h], word) == 0) return 1;
        h = (h + 1) % STOP_HASH_SIZE;
    }
    return 0;
}

/* ========== Sentence data ========== */
typedef struct {
    float *values;
    int *indices;
    int nnz;
} SparseVec;

typedef struct {
    const char *original;     /* pointer into doc buffer (for offset calculation) */
    int original_len;
    int word_count;
    int *word_lengths;        /* length of each valid word */
    int *vowel_counts;        /* vowel count per word (for structural vector) */
    int *dict_indices;        /* dict index per word */
    SparseVec semantic;
    double struct_norm[7];
} Sentence;

static Sentence *sentences = NULL;
static int sentence_count = 0;
static int sentence_cap = 0;

/* ========== Inverted index ========== */
typedef struct {
    int *sent_ids;
    float *tfs;
    int count;
    int cap;
} InvertedList;

static InvertedList *inverted_index = NULL;

/* ========== Output buffer ========== */
static char out_buf[1 << 20];
static int out_pos = 0;

static void flush_out(void) {
    if (out_pos > 0) {
        fwrite(out_buf, 1, out_pos, stdout);
        out_pos = 0;
    }
}

static void out_str(const char *s, int len) {
    if (out_pos + len + 1 > (int)sizeof(out_buf)) flush_out();
    memcpy(out_buf + out_pos, s, len);
    out_pos += len;
    out_buf[out_pos++] = '\n';
}

/* ========== Sentence splitting ========== */
static void add_sentence(const char *text, int len) {
    if (len <= 0) return;
    if (sentence_count >= sentence_cap) {
        sentence_cap = sentence_cap == 0 ? 256 : sentence_cap * 2;
        sentences = (Sentence *)realloc(sentences, sentence_cap * sizeof(Sentence));
    }
    Sentence *s = &sentences[sentence_count];
    s->original = text;
    s->original_len = len;
    s->word_count = 0;
    s->word_lengths = NULL;
    s->vowel_counts = NULL;
    s->dict_indices = NULL;
    s->semantic.indices = NULL;
    s->semantic.values = NULL;
    s->semantic.nnz = 0;
    sentence_count++;
}

static void split_sentences(char *doc, int doc_len) {
    int start = 0;
    for (int i = 0; i < doc_len; i++) {
        if (doc[i] == '.' || doc[i] == '?' || doc[i] == '!' || doc[i] == '\n') {
            add_sentence(doc + start, i - start + 1);
            start = i + 1;
        }
    }
    if (start < doc_len) {
        add_sentence(doc + start, doc_len - start);
    }
}

/* ========== Tokenization ========== */
/* Tokenize, lowercase, filter stopwords, store word_lengths + vowel_counts + dict_indices */
static void tokenize_and_index(Sentence *s, const char *orig_text, int build_dict) {
    int len = s->original_len;
    int cap = 16;
    s->word_lengths = (int *)malloc(cap * sizeof(int));
    s->vowel_counts = (int *)malloc(cap * sizeof(int));
    s->dict_indices = (int *)malloc(cap * sizeof(int));
    s->word_count = 0;

    char buf[256];
    int i = 0;
    while (i < len) {
        while (i < len && (char_flags[(unsigned char)orig_text[i]] & CF_SEP)) i++;
        if (i >= len) break;
        int start = i;
        while (i < len && !(char_flags[(unsigned char)orig_text[i]] & CF_SEP)) i++;
        int wlen = i - start;
        if (wlen > 0) {
            int blen = wlen < 255 ? wlen : 255;
            int vowels = 0;
            for (int j = 0; j < blen; j++) {
                unsigned char c = orig_text[start + j];
                char lc = (c >= 'A' && c <= 'Z') ? c + 32 : c;
                buf[j] = lc;
                if (char_flags[(unsigned char)lc] & CF_VOWEL) vowels++;
            }
            buf[blen] = '\0';
            if (!is_stopword(buf)) {
                if (s->word_count >= cap) {
                    cap *= 2;
                    s->word_lengths = (int *)realloc(s->word_lengths, cap * sizeof(int));
                    s->vowel_counts = (int *)realloc(s->vowel_counts, cap * sizeof(int));
                    s->dict_indices = (int *)realloc(s->dict_indices, cap * sizeof(int));
                }
                s->word_lengths[s->word_count] = blen;
                s->vowel_counts[s->word_count] = vowels;
                int idx;
                if (build_dict) {
                    idx = dict_insert(buf, blen);
                } else {
                    idx = dict_lookup(buf);
                }
                s->dict_indices[s->word_count] = idx;
                s->word_count++;
            }
        }
    }
}

/* ========== Sparse semantic vector ========== */
static int int_compare(const void *a, const void *b) {
    return *(const int *)a - *(const int *)b;
}

static void compute_sparse_semantic(Sentence *s) {
    int n = s->word_count;
    if (n == 0) {
        s->semantic.nnz = 0;
        s->semantic.indices = NULL;
        s->semantic.values = NULL;
        return;
    }
    /* Count valid indices (query words not in dict get -1) */
    int valid = 0;
    for (int j = 0; j < n; j++) {
        if (s->dict_indices[j] >= 0) valid++;
    }
    if (valid == 0) {
        s->semantic.nnz = 0;
        s->semantic.indices = NULL;
        s->semantic.values = NULL;
        return;
    }

    int *tmp = (int *)malloc(valid * sizeof(int));
    int cnt = 0;
    for (int j = 0; j < n; j++) {
        if (s->dict_indices[j] >= 0) tmp[cnt++] = s->dict_indices[j];
    }
    qsort(tmp, cnt, sizeof(int), int_compare);

    int *indices = (int *)malloc(cnt * sizeof(int));
    float *values = (float *)malloc(cnt * sizeof(float));
    int nnz = 0;
    int i = 0;
    while (i < cnt) {
        int cur = tmp[i];
        int tf = 0;
        while (i < cnt && tmp[i] == cur) { tf++; i++; }
        indices[nnz] = cur;
        values[nnz] = (float)tf;
        nnz++;
    }
    double norm = 0;
    for (int k = 0; k < nnz; k++) norm += (double)values[k] * values[k];
    norm = sqrt(norm);
    if (norm > 0) {
        float inv_norm = (float)(1.0 / norm);
        for (int k = 0; k < nnz; k++) values[k] *= inv_norm;
    }
    s->semantic.indices = indices;
    s->semantic.values = values;
    s->semantic.nnz = nnz;
    free(tmp);
}

/* ========== Structural vector ========== */
static void compute_structural_vector(const Sentence *s, const char *orig_text, int orig_len, double *vec) {
    int n = s->word_count;
    if (n == 0) {
        memset(vec, 0, 7 * sizeof(double));
        return;
    }
    double total_len = 0, total_len_sq = 0, total_vowel_ratio = 0;
    for (int i = 0; i < n; i++) {
        int wlen = s->word_lengths[i];
        total_len += wlen;
        total_len_sq += (double)wlen * wlen;
        total_vowel_ratio += (double)s->vowel_counts[i] / wlen;
    }
    double avg_len = total_len / n;
    double variance = total_len_sq / n - avg_len * avg_len;
    double avg_vowel = total_vowel_ratio / n;

    int punct_count = 0, upper_count = 0, digit_count = 0, effective_chars = 0;
    for (int i = 0; i < orig_len; i++) {
        unsigned char c = orig_text[i];
        if (!(char_flags[c] & CF_SPACE)) {
            effective_chars++;
            if (char_flags[c] & CF_PUNCT) punct_count++;
            if (char_flags[c] & CF_UPPER) upper_count++;
            if (char_flags[c] & CF_DIGIT) digit_count++;
        }
    }
    vec[0] = avg_len;
    vec[1] = variance;
    vec[2] = (double)n;
    vec[3] = avg_vowel;
    vec[4] = effective_chars > 0 ? (double)punct_count / effective_chars : 0;
    vec[5] = effective_chars > 0 ? (double)upper_count / effective_chars : 0;
    vec[6] = effective_chars > 0 ? (double)digit_count / effective_chars : 0;
}

static void minmax_normalize(const double *vec, double *out) {
    double mn = vec[0], mx = vec[0];
    for (int i = 1; i < 7; i++) {
        if (vec[i] < mn) mn = vec[i];
        if (vec[i] > mx) mx = vec[i];
    }
    double range = mx - mn;
    if (range == 0) {
        memset(out, 0, 7 * sizeof(double));
        return;
    }
    double inv_range = 1.0 / range;
    for (int i = 0; i < 7; i++) out[i] = (vec[i] - mn) * inv_range;
}

static double cosine_similarity_7(const double *a, const double *b) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < 7; i++) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na == 0 || nb == 0) return 0;
    return dot / sqrt(na * nb);
}

/* ========== Scoring with min-heap ========== */
typedef struct {
    int index;
    double score;
} ScoreEntry;

static int score_compare(const void *a, const void *b) {
    const ScoreEntry *sa = (const ScoreEntry *)a;
    const ScoreEntry *sb = (const ScoreEntry *)b;
    if (sb->score > sa->score) return 1;
    if (sb->score < sa->score) return -1;
    return sa->index - sb->index;
}

static inline int heap_less(const ScoreEntry *a, const ScoreEntry *b) {
    if (a->score != b->score) return a->score < b->score;
    return a->index > b->index;
}

static void heap_sift_down(ScoreEntry *heap, int size, int i) {
    while (1) {
        int smallest = i;
        int l = 2 * i + 1;
        int r = 2 * i + 2;
        if (l < size && heap_less(&heap[l], &heap[smallest])) smallest = l;
        if (r < size && heap_less(&heap[r], &heap[smallest])) smallest = r;
        if (smallest == i) break;
        ScoreEntry tmp = heap[i]; heap[i] = heap[smallest]; heap[smallest] = tmp;
        i = smallest;
    }
}

static void heap_sift_up(ScoreEntry *heap, int i) {
    while (i > 0) {
        int parent = (i - 1) / 2;
        if (heap_less(&heap[i], &heap[parent])) {
            ScoreEntry tmp = heap[i]; heap[i] = heap[parent]; heap[parent] = tmp;
            i = parent;
        } else break;
    }
}

static inline void heap_insert(ScoreEntry *heap, int *heap_size, int K, int idx, double score) {
    if (*heap_size < K) {
        heap[*heap_size].index = idx;
        heap[*heap_size].score = score;
        (*heap_size)++;
        heap_sift_up(heap, *heap_size - 1);
    } else if (score > heap[0].score || (score == heap[0].score && idx < heap[0].index)) {
        heap[0].index = idx;
        heap[0].score = score;
        heap_sift_down(heap, *heap_size, 0);
    }
}

/* ========== Build inverted index ========== */
static void build_inverted_index(void) {
    inverted_index = (InvertedList *)calloc(dict_size, sizeof(InvertedList));
    for (int i = 0; i < sentence_count; i++) {
        SparseVec *sv = &sentences[i].semantic;
        for (int j = 0; j < sv->nnz; j++) {
            int word_id = sv->indices[j];
            InvertedList *il = &inverted_index[word_id];
            if (il->count >= il->cap) {
                il->cap = il->cap == 0 ? INVERTED_BLOCK : il->cap * 2;
                il->sent_ids = (int *)realloc(il->sent_ids, il->cap * sizeof(int));
                il->tfs = (float *)realloc(il->tfs, il->cap * sizeof(float));
            }
            il->sent_ids[il->count] = i;
            il->tfs[il->count] = sv->values[j];
            il->count++;
        }
    }
}

/* ========== Main ========== */
int main(void) {
    init_char_flags();
    load_stopwords("stopList.txt");

    /* Read document */
    FILE *f = fopen("document.txt", "r");
    if (!f) return 1;
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *doc = (char *)malloc(fsize + 1);
    fsize = fread(doc, 1, fsize, f);
    doc[fsize] = '\0';
    fclose(f);

    /* Keep original for structural vector and output */
    char *doc_orig = (char *)malloc(fsize + 1);
    memcpy(doc_orig, doc, fsize + 1);

    /* Read query input */
    char query[10000];
    double alpha;
    int K;
    fgets(query, sizeof(query), stdin);
    int qlen = strlen(query);
    if (qlen > 0 && query[qlen - 1] == '\n') query[--qlen] = '\0';
    scanf("%lf", &alpha);
    scanf("%d", &K);

    /* Split sentences (modifies doc with null terminators) */
    split_sentences(doc, (int)fsize);

    /* Tokenize all sentences, building dictionary */
    for (int i = 0; i < sentence_count; i++) {
        int offset = (int)(sentences[i].original - doc);
        tokenize_and_index(&sentences[i], doc_orig + offset, 1);
    }

    /* Compute sparse semantic vectors */
    for (int i = 0; i < sentence_count; i++) {
        compute_sparse_semantic(&sentences[i]);
    }

    /* Build inverted index */
    build_inverted_index();

    /* Precompute structural vectors */
    double tmp_struct[7];
    for (int i = 0; i < sentence_count; i++) {
        int offset = (int)(sentences[i].original - doc);
        compute_structural_vector(&sentences[i], doc_orig + offset, sentences[i].original_len, tmp_struct);
        minmax_normalize(tmp_struct, sentences[i].struct_norm);
    }

    /* Process query */
    Sentence query_sent;
    memset(&query_sent, 0, sizeof(query_sent));
    query_sent.original = query;
    query_sent.original_len = qlen;
    tokenize_and_index(&query_sent, query, 0);

    /* Compute query semantic vector */
    compute_sparse_semantic(&query_sent);
    SparseVec *query_sem = &query_sent.semantic;

    /* Compute query structural vector */
    double query_struct[7], query_struct_norm[7];
    compute_structural_vector(&query_sent, query, qlen, query_struct);
    minmax_normalize(query_struct, query_struct_norm);

    /* ===== Scoring with inverted index ===== */
    if (K > sentence_count) K = sentence_count;
    if (K <= 0) { flush_out(); return 0; }

    ScoreEntry *heap = (ScoreEntry *)malloc(K * sizeof(ScoreEntry));
    int heap_size = 0;

    if (query_sem->nnz == 0) {
        /* No semantic component - just structural similarity */
        for (int i = 0; i < sentence_count; i++) {
            double s_struct = cosine_similarity_7(query_struct_norm, sentences[i].struct_norm);
            double score = (1.0 - alpha) * s_struct;
            heap_insert(heap, &heap_size, K, i, score);
        }
    } else {
        /* Use inverted index to accumulate semantic dot products */
        float *sem_scores = (float *)calloc(sentence_count, sizeof(float));
        unsigned char *has_overlap = (unsigned char *)calloc(sentence_count, sizeof(unsigned char));

        for (int qi = 0; qi < query_sem->nnz; qi++) {
            int word_id = query_sem->indices[qi];
            float q_val = query_sem->values[qi];
            InvertedList *il = &inverted_index[word_id];
            for (int j = 0; j < il->count; j++) {
                int sid = il->sent_ids[j];
                sem_scores[sid] += q_val * il->tfs[j];
                has_overlap[sid] = 1;
            }
        }

        double one_minus_alpha = 1.0 - alpha;

        for (int i = 0; i < sentence_count; i++) {
            double score;
            if (has_overlap[i]) {
                double s_sem = (double)sem_scores[i];
                double s_struct = cosine_similarity_7(query_struct_norm, sentences[i].struct_norm);
                score = alpha * s_sem + one_minus_alpha * s_struct;
            } else {
                /* Semantic cosine is 0, score = (1-alpha) * structural */
                /* Early pruning: max possible score is one_minus_alpha * 1.0 */
                if (heap_size >= K) {
                    if (one_minus_alpha < heap[0].score) continue;
                    if (one_minus_alpha == heap[0].score && i > heap[0].index) continue;
                }
                double s_struct = cosine_similarity_7(query_struct_norm, sentences[i].struct_norm);
                score = one_minus_alpha * s_struct;
            }
            heap_insert(heap, &heap_size, K, i, score);
        }

        free(sem_scores);
        free(has_overlap);
    }

    /* Sort top-K results */
    qsort(heap, heap_size, sizeof(ScoreEntry), score_compare);

    /* Output using original text */
    for (int i = 0; i < heap_size; i++) {
        int idx = heap[i].index;
        int offset = (int)(sentences[idx].original - doc);
        const char *s = doc_orig + offset;
        int slen = sentences[idx].original_len;
        /* skip leading whitespace */
        int start = 0;
        while (start < slen && (char_flags[(unsigned char)s[start]] & CF_SPACE)) start++;
        /* find actual end (exclude trailing null from delimiter replacement) */
        int end = slen;
        while (end > start && s[end - 1] == '\0') end--;
        if (end > start) {
            out_str(s + start, end - start);
        }
    }
    flush_out();

    return 0;
}
