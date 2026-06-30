#include <stdio.h>
#include <stdlib.h>

typedef struct node {
    int id, name;
    int type; // 0交换机 1计算机 2打印机
    struct node* parent;
    struct node* child[9];
} node;

node* newNode(int id, int type, int name) {
    node* ptr = (node *)malloc(sizeof(node));
    ptr->id = id;
    ptr->type = type;
    ptr->parent = NULL;
    ptr->name = name;
    for(int i = 0; i < 9; i++) {
        ptr->child[i] = NULL;
    }
    return ptr;
}

node* findNode(int targetId, node* root) {
    if(root->id == targetId) return root;
    for(int i = 0; i < 8; i++) {
        if(root->child[i] != NULL) {
            node* res = findNode(targetId, root->child[i]);
            if(res != NULL) return res;
        }
    }
    return NULL;
}

void addNode(int id, int parentId, int type, int port, node* root, int name) {
    node* cur = newNode(id, type, name);
    node* parent = findNode(parentId, root);
    cur->parent = parent;
    parent->child[port] = cur;
}

int dis[305], vis[305];
int minDis = INT_MAX;

void disTrav(node* cur, int curDis) {
    if(vis[cur->id]) return;
    vis[cur->id] = 1;

    if(cur->type == 1) {
        disTrav(cur->parent, curDis + 1);
    } else if(cur->type == 2) {
        dis[cur->id] = curDis;
        minDis = minDis < curDis ? minDis : curDis;
        return;
    } else {
        if(cur->parent != NULL) disTrav(cur->parent, curDis + 1);
        for(int i = 0; i < 8; i++) {
            if(cur->child[i] != NULL)
                disTrav(cur->child[i], curDis + 1);
        }
    }
}


int flag = 0;

node* findPrinter(node* root) {
    if(flag) return NULL;
    if(root->type == 2 && dis[root->id] == minDis) return root; 
    if(root->type == 0) {
        for(int i = 0; i < 8; i++) {
            if(root->child[i] != NULL) {
                node* res = findPrinter(root->child[i]);
                if(res != NULL) return res;
            }
        }
    }
    return NULL;
}

int road[305];
int targetId;
void printRoad(node* cur, int curLen) {
    if(flag) return;

    if(cur->type == 2 && cur->id == targetId) {
        flag = 1;

        for(int i = 0; i < curLen; i++) {
            printf("%d ", road[i]);
        }
        return;

    } else if(cur->type == 0) {
        road[curLen] = cur->name;
        
        if(cur->parent != NULL) printRoad(cur->parent, curLen + 1);
        for(int i = 0; i < 8; i++) {
            if(cur->child[i] != NULL) {
                printRoad(cur->child[i], curLen + 1);
            }
        }
    }
    return;
}

int main() {

    FILE *fin;
    fin = fopen("in.txt", "r");

    int id, parentId, type, port;
    node* root = newNode(0, 0, 0);
    fscanf(fin, "%d%d%d%d", &id, &parentId, &type, &port);

    int n, startId;
    scanf("%d%d", &n, &startId);

    for(int i = 1; i < n; i++) {
        fscanf(fin, "%d%d%d%d", &id, &parentId, &type, &port);
        addNode(i, parentId, type, port, root, id);
    }
    fclose(fin);

    node* startNode = findNode(startId, root);
    disTrav(startNode, 0);

    flag = 0;
    node* des = findPrinter(root);
    flag = 0;

    printf("%d ", des->name);
    targetId = des->id;
    printRoad(startNode->parent, des->id, 0);

    return 0;
}