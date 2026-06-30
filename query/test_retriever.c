#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <assert.h>

#define MAX_SENTENCES 1000
#define MAX_SENTENCE_LEN 10000
#define MAX_WORDS 50000
#define MAX_WORD_LEN 256
#define MAX_DICT_SIZE 50000
#define MAX_STOPWORDS 1000
#define MAX_TOKENS_PER_SENT 1000
#define MAX_DOC_SIZE 1000000
#define EPS 1e-4

char stopwords[MAX_STOPWORDS][MAX_WORD_LEN];
int stopword_count = 0;
char sentences[MAX_SENTENCES][MAX_SENTENCE_LEN];
int sentence_count = 0;
char dict[MAX_DICT_SIZE][MAX_WORD_LEN];
int dict_size = 0;

typedef struct {
    char words[MAX_TOKENS_PER_SENT][MAX_WORD_LEN];
    int word_count;
} TokenList;

TokenList sent_tokens[MAX_SENTENCES];

void load_stopwords(const char *filename) {
    FILE *f = fopen(filename, "r");
    if (!f) return;
    char buf[MAX_WORD_LEN];
    while (fscanf(f, "%s", buf) == 1) {
        strcpy(stopwords[stopword_count++], buf);
    }
    fclose(f);
}

int is_stopword(const char *word) {
    int lo = 0, hi = stopword_count - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        int cmp = strcmp(word, stopwords[mid]);
        if (cmp == 0) return 1;
        if (cmp < 0) hi = mid - 1;
        else lo = mid + 1;
    }
    return 0;
}

void split_sentences(const char *doc) {
    sentence_count = 0;
    int i = 0, start = 0;
    int len = strlen(doc);
    while (i < len) {
        if (doc[i] == '.' || doc[i] == '?' || doc[i] == '!' || doc[i] == '\n') {
            int end = i + 1;
            if (end - start > 0) {
                int slen = end - start;
                strncpy(sentences[sentence_count], doc + start, slen);
                sentences[sentence_count][slen] = '\0';
                sentence_count++;
            }
            start = end;
        }
        i++;
    }
    if (start < len) {
        strcpy(sentences[sentence_count], doc + start);
        sentence_count++;
    }
}

int is_separator(char c) {
    if (c == '\'') return 0;
    if (isspace((unsigned char)c)) return 1;
    if (ispunct((unsigned char)c)) return 1;
    return 0;
}

void tokenize(const char *text, TokenList *tl) {
    tl->word_count = 0;
    int len = strlen(text);
    int i = 0;
    while (i < len) {
        while (i < len && is_separator(text[i])) i++;
        if (i >= len) break;
        int start = i;
        while (i < len && !is_separator(text[i])) i++;
        int wlen = i - start;
        if (wlen > 0 && wlen < MAX_WORD_LEN) {
            for (int j = 0; j < wlen; j++) {
                tl->words[tl->word_count][j] = tolower((unsigned char)text[start + j]);
            }
            tl->words[tl->word_count][wlen] = '\0';
            if (!is_stopword(tl->words[tl->word_count])) {
                tl->word_count++;
            }
        }
    }
}

int find_in_dict(const char *word) {
    for (int i = 0; i < dict_size; i++) {
        if (strcmp(dict[i], word) == 0) return i;
    }
    return -1;
}

int add_to_dict(const char *word) {
    int idx = find_in_dict(word);
    if (idx >= 0) return idx;
    strcpy(dict[dict_size], word);
    return dict_size++;
}

void build_dictionary() {
    dict_size = 0;
    for (int i = 0; i < sentence_count; i++) {
        for (int j = 0; j < sent_tokens[i].word_count; j++) {
            add_to_dict(sent_tokens[i].words[j]);
        }
    }
}

int is_vowel(char c) {
    c = tolower((unsigned char)c);
    return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u';
}

void compute_structural_vector(const char *original_sentence, TokenList *tl, double *vec) {
    int n = tl->word_count;
    if (n == 0) { memset(vec, 0, sizeof(double) * 7); return; }
    double total_len = 0, total_len_sq = 0, total_vowel_ratio = 0;
    for (int i = 0; i < n; i++) {
        int wlen = strlen(tl->words[i]);
        total_len += wlen;
        total_len_sq += (double)wlen * wlen;
        int vowels = 0;
        for (int j = 0; j < wlen; j++) {
            if (is_vowel(tl->words[i][j])) vowels++;
        }
        total_vowel_ratio += (double)vowels / wlen;
    }
    double avg_len = total_len / n;
    double variance = total_len_sq / n - avg_len * avg_len;
    double avg_vowel = total_vowel_ratio / n;
    int punct_count = 0, upper_count = 0, digit_count = 0, effective_chars = 0;
    int slen = strlen(original_sentence);
    for (int i = 0; i < slen; i++) {
        unsigned char c = original_sentence[i];
        if (!isspace(c)) {
            effective_chars++;
            if (ispunct(c)) punct_count++;
            if (isupper(c)) upper_count++;
            if (isdigit(c)) digit_count++;
        }
    }
    vec[0] = avg_len;
    vec[1] = variance;
    vec[2] = (double)n;
    vec[3] = avg_vowel;
    vec[4] = (effective_chars > 0) ? (double)punct_count / effective_chars : 0;
    vec[5] = (effective_chars > 0) ? (double)upper_count / effective_chars : 0;
    vec[6] = (effective_chars > 0) ? (double)digit_count / effective_chars : 0;
}

void l2_normalize(double *vec, double *out, int dim) {
    double norm = 0;
    for (int i = 0; i < dim; i++) norm += vec[i] * vec[i];
    norm = sqrt(norm);
    if (norm == 0) { memset(out, 0, sizeof(double) * dim); return; }
    for (int i = 0; i < dim; i++) out[i] = vec[i] / norm;
}

void minmax_normalize(double *vec, double *out, int dim) {
    double mn = vec[0], mx = vec[0];
    for (int i = 1; i < dim; i++) {
        if (vec[i] < mn) mn = vec[i];
        if (vec[i] > mx) mx = vec[i];
    }
    double range = mx - mn;
    if (range == 0) { memset(out, 0, sizeof(double) * dim); return; }
    for (int i = 0; i < dim; i++) out[i] = (vec[i] - mn) / range;
}

double cosine_similarity(double *a, double *b, int dim) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < dim; i++) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na == 0 || nb == 0) return 0;
    return dot / (sqrt(na) * sqrt(nb));
}

void test_sentence_split() {
    printf("=== Test: Sentence Splitting ===\n");
    const char *doc = "Code generation models can translate natural language to source code."
        " These models are often based on large language models like GPT."
        " Evaluating the robustness of code generation is important for reliability."
        " Robustness refers to the ability to handle small changes in input."
        " Perturbations can be applied to the input prompts to test robustness."
        " Common perturbations include typos, paraphrasing, and changes in formatting."
        " The pass@k metric measures the success rate of generated code."
        " Another metric is the robustness pass@k which considers worst-case performance."
        " Fine-tuning with augmented data can improve model robustness."
        " Future work should focus on better evaluation benchmarks.";
    split_sentences(doc);
    printf("Sentence count: %d (expected 10)\n", sentence_count);
    assert(sentence_count == 10);
    printf("PASSED\n\n");
}

void test_dictionary() {
    printf("=== Test: Dictionary Construction ===\n");
    const char *expected[] = {
        "code","generation","models","translate","natural","language","source",
        "based","gpt","evaluating","robustness","reliability","refers","ability",
        "handle","input","perturbations","applied","prompts","test","common",
        "typos","paraphrasing","formatting","pass","metric","measures","success",
        "rate","generated","considers","worst","performance","fine","tuning",
        "augmented","data","improve","model","future","focus","evaluation","benchmarks"
    };
    for (int i = 0; i < sentence_count; i++) {
        tokenize(sentences[i], &sent_tokens[i]);
    }
    build_dictionary();
    printf("Dict size: %d (expected 43)\n", dict_size);
    assert(dict_size == 43);
    for (int i = 0; i < 43; i++) {
        if (strcmp(dict[i], expected[i]) != 0) {
            printf("FAIL at index %d: got '%s', expected '%s'\n", i, dict[i], expected[i]);
            assert(0);
        }
    }
    printf("PASSED\n\n");
}

void test_query_structural_vector() {
    printf("=== Test: Query Structural Vector ===\n");
    const char *query = "How can we evaluate or test the robustness of code generation models?";
    TokenList qt;
    tokenize(query, &qt);
    printf("Query valid words: %d (expected 6)\n", qt.word_count);
    assert(qt.word_count == 6);
    double sv[7];
    compute_structural_vector(query, &qt, sv);
    printf("avg_len=%.6f (exp 7.0)\n", sv[0]);
    printf("variance=%.6f (exp 6.333333)\n", sv[1]);
    printf("word_count=%.6f (exp 6.0)\n", sv[2]);
    printf("avg_vowel=%.6f (exp 0.418056)\n", sv[3]);
    printf("punct_density=%.6f (exp 0.017241)\n", sv[4]);
    printf("upper_density=%.6f (exp 0.017241)\n", sv[5]);
    printf("digit_density=%.6f (exp 0.0)\n", sv[6]);
    assert(fabs(sv[0] - 7.0) < EPS);
    assert(fabs(sv[1] - 6.333333) < EPS);
    assert(fabs(sv[2] - 6.0) < EPS);
    assert(fabs(sv[3] - 0.418056) < EPS);
    assert(fabs(sv[4] - 0.017241) < EPS);
    assert(fabs(sv[5] - 0.017241) < EPS);
    assert(fabs(sv[6] - 0.0) < EPS);
    printf("PASSED\n\n");
}

void test_query_structural_normalized() {
    printf("=== Test: Query Structural Normalized ===\n");
    const char *query = "How can we evaluate or test the robustness of code generation models?";
    TokenList qt;
    tokenize(query, &qt);
    double sv[7], svn[7];
    compute_structural_vector(query, &qt, sv);
    minmax_normalize(sv, svn, 7);
    double expected[] = {1.0, 0.904762, 0.857143, 0.059722, 0.002463, 0.002463, 0.0};
    for (int i = 0; i < 7; i++) {
        printf("[%d] = %.6f (exp %.6f)\n", i, svn[i], expected[i]);
        assert(fabs(svn[i] - expected[i]) < EPS);
    }
    printf("PASSED\n\n");
}

void test_query_semantic_normalized() {
    printf("=== Test: Query Semantic Normalized ===\n");
    const char *query = "How can we evaluate or test the robustness of code generation models?";
    TokenList qt;
    tokenize(query, &qt);
    double sv[MAX_DICT_SIZE], svn[MAX_DICT_SIZE];
    memset(sv, 0, sizeof(double) * dict_size);
    for (int j = 0; j < qt.word_count; j++) {
        int idx = find_in_dict(qt.words[j]);
        if (idx >= 0) sv[idx] += 1.0;
    }
    l2_normalize(sv, svn, dict_size);
    printf("[0]=%.6f (exp 0.447214)\n", svn[0]);
    printf("[1]=%.6f (exp 0.447214)\n", svn[1]);
    printf("[2]=%.6f (exp 0.447214)\n", svn[2]);
    printf("[10]=%.6f (exp 0.447214)\n", svn[10]);
    printf("[19]=%.6f (exp 0.447214)\n", svn[19]);
    assert(fabs(svn[0] - 0.447214) < EPS);
    assert(fabs(svn[1] - 0.447214) < EPS);
    assert(fabs(svn[2] - 0.447214) < EPS);
    assert(fabs(svn[10] - 0.447214) < EPS);
    assert(fabs(svn[19] - 0.447214) < EPS);
    printf("PASSED\n\n");
}

void test_hybrid_scores() {
    printf("=== Test: Hybrid Similarity Scores ===\n");
    double alpha = 0.6;
    const char *query = "How can we evaluate or test the robustness of code generation models?";
    TokenList qt;
    tokenize(query, &qt);
    double qsem[MAX_DICT_SIZE], qsem_n[MAX_DICT_SIZE];
    memset(qsem, 0, sizeof(double) * dict_size);
    for (int j = 0; j < qt.word_count; j++) {
        int idx = find_in_dict(qt.words[j]);
        if (idx >= 0) qsem[idx] += 1.0;
    }
    l2_normalize(qsem, qsem_n, dict_size);
    double qstruct[7], qstruct_n[7];
    compute_structural_vector(query, &qt, qstruct);
    minmax_normalize(qstruct, qstruct_n, 7);
    double sem_vecs[MAX_SENTENCES][50];
    double sem_n[MAX_SENTENCES][50];
    double str_vecs[MAX_SENTENCES][7];
    double str_n[MAX_SENTENCES][7];
    for (int i = 0; i < sentence_count; i++) {
        memset(sem_vecs[i], 0, sizeof(double) * dict_size);
        for (int j = 0; j < sent_tokens[i].word_count; j++) {
            int idx = find_in_dict(sent_tokens[i].words[j]);
            if (idx >= 0) sem_vecs[i][idx] += 1.0;
        }
        l2_normalize(sem_vecs[i], sem_n[i], dict_size);
        compute_structural_vector(sentences[i], &sent_tokens[i], str_vecs[i]);
        minmax_normalize(str_vecs[i], str_n[i], 7);
    }
    double expected_hybrid[] = {0.0, 0.0, 0.753923, 0.0, 0.613935, 0.0, 0.0, 0.0, 0.0, 0.0};
    expected_hybrid[0] = 0.725697;
    int check_idx[] = {0, 2, 4};
    double check_val[] = {0.725697, 0.753923, 0.613935};
    for (int ci = 0; ci < 3; ci++) {
        int i = check_idx[ci];
        double s_sem = cosine_similarity(qsem_n, sem_n[i], dict_size);
        double s_str = cosine_similarity(qstruct_n, str_n[i], 7);
        double hybrid = alpha * s_sem + (1.0 - alpha) * s_str;
        printf("Sent %d: hybrid=%.6f (exp %.6f) sem=%.6f str=%.6f\n", i, hybrid, check_val[ci], s_sem, s_str);
        assert(fabs(hybrid - check_val[ci]) < EPS);
    }
    printf("PASSED\n\n");
}

int main() {
    load_stopwords("stopList.txt");
    test_sentence_split();
    test_dictionary();
    test_query_structural_vector();
    test_query_structural_normalized();
    test_query_semantic_normalized();
    test_hybrid_scores();
    printf("=== ALL TESTS PASSED ===\n");
    return 0;
}
