#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define NHASH 3001
#define MULT 37

typedef char* KeyType;
typedef char ValueType;

typedef struct HashNode {
    KeyType key;
    ValueType value;
    struct HashNode* next;
} HashNode;

typedef struct HashTable {
    HashNode** buckets;
    int size;
} HashTable;

unsigned int hashFunction(KeyType key, int table_size) {
    unsigned int h=0;
    char *p;
    for(p = key; *p!='\0'; p++)
        h = MULT*h + *p;
    return h % table_size;
}

HashTable* createHashTable(int size) {
    HashTable* table = (HashTable*)malloc(sizeof(HashTable));
    if (!table) return NULL;
    table->size = size;
    table->buckets = (HashNode**)calloc(size, sizeof(HashNode*));
    return table;
}

int insertElement(HashTable* table, KeyType key, ValueType value) {
    if (!table) return -1;

    unsigned int index = hashFunction(key, table->size);
    HashNode* current = table->buckets[index];
    HashNode* prev = NULL;
    
    while (current != NULL && strcmp(current->key, key) < 0) {
        prev = current;
        current = current->next;
    }
    
    if (current != NULL && strcmp(current->key, key) == 0) {
        current->value = value;
        return 0;
    }
    
    HashNode* new_node = (HashNode*)malloc(sizeof(HashNode));
    if (!new_node) return -1; 
    new_node->key = key;
    new_node->value = value;

    if (prev == NULL) {
        new_node->next = table->buckets[index];
        table->buckets[index] = new_node;
    } else {
        new_node->next = current;
        prev->next = new_node;
    }
    return 0;
}

void searchHashElement(HashTable* table, KeyType key, int* isFound, int* cmpCount) {
    *isFound = 0;
    *cmpCount = 0;
    if (!table) return;

    unsigned int index = hashFunction(key, table->size);
    HashNode* current = table->buckets[index];

    while (current != NULL) {
        (*cmpCount)++;
        int cmp = strcmp(current->key, key);
        if(cmp == 0) {
            *isFound = 1;
            return;
        }
        if(cmp > 0) {
            break;
        }
        current = current->next;
    }
}

char dic[3505][25];
int wordCnt = 0;
int dicIndex[27];

void lowerBound(char tar[], int left, int right, int* isFound, int* cmpCount) {
    *isFound = 0;
    *cmpCount = 0;

    while(left <= right) {
        int mid = left + ((right - left) >> 1);
        (*cmpCount)++;
        int tmp = strcmp(dic[mid], tar);
        if(tmp == 0) {  
            *isFound = 1;
            return;
        }else if(tmp < 0) {
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
}

void indexSearch(char word[], int* isFound, int* cmpCount) {
    int id = word[0] - 'a';
    lowerBound(word, dicIndex[id], dicIndex[id + 1] - 1, isFound, cmpCount);
}

int main() {
    
    FILE *fin = fopen("dictionary3000.txt", "r");
    if (!fin) return 1;

    HashTable* hashDic = createHashTable(NHASH);

    while(fscanf(fin, "%s", dic[wordCnt]) == 1) {
        insertElement(hashDic, dic[wordCnt], 0); 
        wordCnt++;
    }
    fclose(fin);
    
    int pos = 0;
    for (int k = 0; k < 26; k++) {
        while (pos < wordCnt && dic[pos][0] < 'a' + k) {
            pos++;
        }
        dicIndex[k] = pos;
    }
    dicIndex[26] = wordCnt;

    char str[25];
    int type;
    while(scanf("%s %d", str, &type) != EOF) {
        int isFound = 0;
        int cmpCount = 0;

        if(type == 1) {
            for (int i = 0; i < wordCnt; i++) {
                cmpCount++;
                int cmp = strcmp(dic[i], str);
                if (cmp == 0) {
                    isFound = 1;
                    break;
                }
                if (cmp > 0) {
                    break;
                }
            }
        } else if(type == 2) {
            lowerBound(str, 0, wordCnt - 1, &isFound, &cmpCount);
        } else if(type == 3) {
            indexSearch(str, &isFound, &cmpCount);
        } else {
            searchHashElement(hashDic, str, &isFound, &cmpCount);
        }

        printf("%d %d\n", isFound, cmpCount);
    }

    return 0;
}