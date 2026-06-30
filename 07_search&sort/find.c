#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define MAX_WORDS 3505
#define MAX_LEN 25
#define NHASH 3001
#define MULT 37

// Global dictionary storage
char dictionary[MAX_WORDS][MAX_LEN];
int dict_size = 0;

// Hash function as provided in the problem description
unsigned int hash(char *str) {
    unsigned int h = 0;
    char *p;
    for (p = str; *p != '\0'; p++)
        h = MULT * h + *p;
    return h % NHASH;
}

// Node structure for the hash table's linked list (Chain addressing)
typedef struct Node {
    char word[MAX_LEN];
    struct Node *next;
} Node;

Node *hash_table[NHASH];

int main() {
    // 1. Read the dictionary file
    FILE *fp = fopen("dictionary3000.txt", "r");
    if (fp == NULL) {
        return 0;
    }

    // fscanf %s automatically skips all whitespace, including \n and \r\n.
    while (fscanf(fp, "%24s", dictionary[dict_size]) == 1) {
        dict_size++;
    }
    fclose(fp);

    // 2. Pre-process: Build Index Table (for Mode 3)
    // The index table stores the starting position and count for words starting with each letter 'a'-'z'.
    int start_pos[26];
    int count_in_idx[26];
    for (int i = 0; i < 26; i++) count_in_idx[i] = 0;
    for (int i = 0; i < dict_size; i++) {
        int first_char_idx = dictionary[i][0] - 'a';
        if (first_char_idx >= 0 && first_char_idx < 26) {
            count_in_idx[first_char_idx]++;
        }
    }

    int current_start = 0;
    for (int i = 0; i < 26; i++) {
        start_pos[i] = current_start;
        current_start += count_in_idx[i];
    }

    // 3. Pre-process: Build Hash Table (for Mode 4)
    // Since the dictionary is already sorted, appending words to the hash buckets
    // sequentially will result in sorted linked lists in each bucket.
    for (int i = 0; i < NHASH; i++) {
        hash_table[i] = NULL;
    }
    for (int i = 0; i < dict_size; i++) {
        unsigned int h = hash(dictionary[i]);
        Node *newNode = (Node *)malloc(sizeof(Node));
        if (!newNode) break;
        strcpy(newNode->word, dictionary[i]);
        newNode->next = NULL;

        if (hash_table[h] == NULL) {
            hash_table[h] = newNode;
        } else {
            // Find the last node in the current bucket to keep the list sorted
            Node *temp = hash_table[h];
            while (temp->next != NULL) {
                temp = temp->next;
            }
            temp->next = newNode;
        }
    }

    // 4. Read input: target word and search mode
    char target[MAX_LEN];
    int mode;
    if (scanf("%s %d", target, &mode) != 2) {
        return 0;
    }

    int found = 0;
    int comparisons = 0;

    if (mode == 1) {
        // Mode 1: Sequential Search
        // Stop when word is found or when a word larger than target is encountered.
        for (int i = 0; i < dict_size; i++) {
            comparisons++;
            int res = strcmp(dictionary[i], target);
            if (res == 0) {
                found = 1;
                break;
            }
            if (res > 0) {
                break;
            }
        }
    } else if (mode == 2) {
        // Mode 2: Bisection (Binary) Search
        int low = 0, high = dict_size - 1;
        while (low <= high) {
            comparisons++;
            int mid = low + (high - low) / 2;
            int res = strcmp(dictionary[mid], target);
            if (res == 0) {
                found = 1;
                break;
            } else if (res < 0) {
                low = mid + 1;
            } else {
                high = mid - 1;
            }
        }
    } else if (mode == 3) {
        // Mode 3: Index Table + Bisection Search
        int idx = target[0] - 'a';
        if (idx >= 0 && idx < 26 && count_in_idx[idx] > 0) {
            int low = start_pos[idx];
            int high = start_pos[idx] + count_in_idx[idx] - 1;
            while (low <= high) {
                comparisons++;
                int mid = low + (high - low) / 2;
                int res = strcmp(dictionary[mid], target);
                if (res == 0) {
                    found = 1;
                    break;
                } else if (res < 0) {
                    low = mid + 1;
                } else {
                    high = mid - 1;
                }
            }
        }
    } else if (mode == 4) {
        // Mode 4: Hash Search with Chaining
        unsigned int h = hash(target);
        Node *p = hash_table[h];
        while (p != NULL) {
            comparisons++;
            int res = strcmp(p->word, target);
            if (res == 0) {
                found = 1;
                break;
            }
            // Stop if the current word in the chain is lexicographically larger than target
            if (res > 0) {
                break;
            }
            p = p->next;
        }
    }

    // 5. Output result
    printf("%d %d\n", found, comparisons);

    // Clean up memory
    for (int i = 0; i < NHASH; i++) {
        Node *p = hash_table[i];
        while (p != NULL) {
            Node *temp = p;
            p = p->next;
            free(temp);
        }
    }

    return 0;
}
