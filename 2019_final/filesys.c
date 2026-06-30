#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef struct node {
    int type; // 1 目录 0 文件
    char name[25];
    int date;
    struct node* child[101];
    int childCnt;
    int layer;
    int code[100];
} node;

node* res[101];
int resCnt = 0;

int fileCmp(const void *a, const void *b) {
    const node *x = *(const node **)a;
    const node *y = *(const node **)b;
    if(x->date == y->date) {
        if(x->layer == y->layer) {
            for(int i = 0; i < x->layer; i++) {
                if(x->code[i] != y->code[i])
                    return x->code[i] > y->code[i] ? 1 : -1;
            }
            return 0;
        }
        return x->layer > y->layer ? 1 : -1;
    }
    return x->date < y->date ? 1 : -1;
}

void findAllFile(char* targetName, node* root) {
    if(root->type == 0 && strcmp(root->name, targetName) == 0) res[resCnt++] = root;

    for(int i = 0; i < root->childCnt; i++) {
        findAllFile(targetName, root->child[i]);
    }
}

node* findNode(char* targetName, node* root) {
    if(root->type == 0) return NULL;
    if(strcmp(root->name, targetName) == 0) return root;

    for(int i = 0; i < root->childCnt; i++) {
        node* tmp = findNode(targetName, root->child[i]);
        if(tmp != NULL) return tmp;
    }

    return NULL;
}

node* addNode(char* name, char* parentName, int type, int date, node* root) {
    node* cur = (node *)malloc(sizeof(node));

    cur->type = type;
    cur->date = date;
    strcpy(cur->name, name);
    if(type == 1) {
        for(int i = 0; i < 101; i++) cur->child[i] = NULL;
        cur->childCnt = 0;
    }

    node* parent = findNode(parentName, root);

    cur->layer = parent->layer + 1;
    for(int i = 0; i < parent->layer; i++) cur->code[i] = parent->code[i];
    cur->code[parent->layer] = parent->childCnt;

    parent->child[parent->childCnt] = cur;
    parent->childCnt++;

    return cur;
}

void printNode(node* target, node* root) {
    printf("%s:", root->name);

    node* cur = root;
    for(int i = 0; i < target->layer; i++) {
        cur = cur->child[target->code[i]];
        printf("\\%s", cur->name);
    }

    printf("\n");
}

int main() {
    
    int fileCnt;
    char target[25];
    scanf("%d%s", &fileCnt, target);

    FILE* fin;
    fin = fopen("files.txt", "r");

    int type, date;
    char name[25], parentName[25];

    node* root = (node *)malloc(sizeof(node));
    fscanf(fin, "%s%s%d%d", root->name, parentName, &root->type, &root->date);
    root->layer = 0;
    root->childCnt = 0;
    for(int i = 0; i < 100; i++) root->child[i] = NULL;

    for(int i = 1; i < fileCnt; i++) {
        fscanf(fin, "%s%s%d%d", name, parentName, &type, &date);
        addNode(name, parentName, type, date, root);
    }

    fclose(fin);

    findAllFile(target, root);
    qsort(res, resCnt, sizeof(node*), fileCmp);

    for(int i = 0; i < resCnt; i++) {
        printNode(res[i], root);
    }
    
    return 0;
}