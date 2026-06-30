#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#define MAXN 10005

typedef struct node node;
typedef struct node *nptr;

struct node {
    int id;
    int v;
    int weight;
    nptr next;
};

int vis[MAXN];
int dis[MAXN];
int from[MAXN]; // 记录每个点分别是由哪条边加入的最小生成树
int ans[MAXN];  // 记录用来构建最小生成树的边集
nptr head[MAXN];

nptr newnode() {
    return (nptr)malloc(sizeof(node));
}

nptr getnode(int id, int v, int weight) {
    nptr p = newnode();
    p->id = id;
    p->v = v;
    p->weight = weight;
    p->next = NULL;
    return p;
}

void addedge(int id, int u, int v, int weight) {
    nptr e = getnode(id, v, weight);
    e->next = head[u];
    head[u] = e;
}

int main() {
    int n, m, cnt = 0, start;
    int totalWeight = 0;
    scanf("%d%d", &n, &m);

    int id, u, v, weight;
    for (int i = 0; i < m; i++) {
        sacnf("%d%d%d%d", &d, &u, &v, &weight);
        addedge(id, u, v, weight);
        addedge(id, v, u, weight);
    }
    
}