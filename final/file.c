#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef struct node {
    int type; // 1 目录 0 文件
    char name[25];

    struct node* child[101];
    int childCnt;
    int vol;
    
    struct node* parent;
} node;

node* findNode(char* targetName, node* root) {
    if(strcmp(root->name, targetName) == 0) return root;

    for(int i = 0; i < root->childCnt; i++) {
        if(root->child[i] != NULL) {
            node* tmp = findNode(targetName, root->child[i]);
            if(tmp != NULL) return tmp;
        }
    }

    return NULL;
}

node* addNode(char* name, char* parentName, int type, int vol, node* root) {
    node* cur = (node *)malloc(sizeof(node));

    cur->type = type;
    cur->vol = vol;
    strcpy(cur->name, name);
    for(int i = 0; i < 101; i++) cur->child[i] = NULL;
    cur->childCnt = 0;

    cur->parent = findNode(parentName, root);
    cur->parent->child[cur->parent->childCnt] = cur;
    cur->parent->childCnt++;

    return cur;
}

void delFile(char* targetName, char* parentName, node* root) {
    node* cur = findNode(parentName, root);
    if(cur == NULL) {
        return;
    }

    int freeVol = 0, flag = 0;
    for(int i = 0; i < cur->childCnt; i++) {
        if(cur->child[i] != NULL && strcmp(cur->child[i]->name, targetName) == 0) {
            freeVol = cur->child[i]->vol;
            cur->child[i] = NULL;
            flag = 1;
            break;
        }
    }

    if(flag == 0) {
        return;
    }

    cur->vol -= freeVol;
    while(cur->parent != NULL) {
        cur->parent->vol -= freeVol;
        cur = cur->parent;
    }
}

node* queue[1000];
int front = 0, back = 0;

void printNode(node* root) {
    front = 0; back = 0;
    queue[back++] = root;

    while(back != front) {
        node* cur = queue[front];
        front = (front + 1) % 1000;

        printf("%s %d\n", cur->name, cur->vol);

        if(cur->type == 1) {
            for(int i = 0; i < cur->childCnt; i++) {
                if(cur->child[i] != NULL && cur->child[i]->type == 1) {
                    queue[back] = cur->child[i];
                    back = (back + 1) % 1000;
                }
            }
        }
    }
}

int main() {

    /* 文件读入，建树开始 */
    FILE* fin;
    fin = fopen("in.txt", "r");

    int type, vol, fileCnt, totalVol;
    char name[25], parentName[25];

    fscanf(fin, "%d%d", &totalVol, &fileCnt);

    node* root = (node *)malloc(sizeof(node));
    fscanf(fin, "%s%s%d%d", root->name, parentName, &root->type, &root->vol);
    root->childCnt = 0;
    root->parent = NULL;
    for(int i = 0; i < 101; i++) root->child[i] = NULL;

    for(int i = 1; i < fileCnt; i++) {
        fscanf(fin, "%s%s%d%d", name, parentName, &type, &vol);
        addNode(name, parentName, type, vol, root);
    }

    fclose(fin);
    /*文件读入，建树结束*/

    /*命令行读入开始*/
    char buff[500];
    for(int i = 0; i < 500; i++) buff[i] = '\0';
    fgets(buff, 500, stdin);
    int len = strlen(buff);
    buff[--len] = '\0';

    while(strcmp(buff, "EOF") != 0) {
        for(int i = 0; i < 25; i++) parentName[i] = '\0';
        for(int i = 0; i < 25; i++) name[i] = '\0';

        int i = len - 1;
        while(i > 0 && buff[i] != '\\') i--;

        int k = i; // k是中间的斜杠
        i--;
        while(i > 0 && buff[i] != '\\') i--;
        // i是左端的斜杠（或字符串开头）

        memcpy(parentName, buff + i + 1, k - i - 1);
        memcpy(name, buff + k + 1, len - k);

        delFile(name, parentName, root);

        for(int i = 0; i < 500; i++) buff[i] = '\0';

        fgets(buff, 500, stdin);
        len = strlen(buff);
        buff[--len] = '\0';
    }
    
    printNode(root);

    return 0;
}