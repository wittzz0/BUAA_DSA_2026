#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#define N 100

int edge[N][N];
int n_ver, n_edge;

int vis[N];
void clear() {
    for(int i = 0; i < n_ver; i++) {
        vis[i] = 0;
    }
}

int queue[N];
void bfs(int root) {
    clear();
    int front = 0, back = 0;
    queue[back++] = root;
    vis[root] = 1;

    while(front != back) {
        printf("%d ", queue[front]);
        int cur = queue[front++];

        for(int i = 0; i < n_ver; i++) {
            if(vis[i] == 0 && edge[cur][i] == 1) {
                queue[back++] = i;
                vis[i] = 1;
            }
        }
    }
}

void dfs(int root) {
    printf("%d ", root);
    vis[root] = 1;

    for(int i = 0; i < n_ver; i++) {
        if(vis[i] == 0 && edge[root][i] == 1) {
            dfs(i);
        }
    }
}

int main() {
    scanf("%d%d", &n_ver, &n_edge);
    for(int i = 0; i < n_edge; i++) {
        int x, y;
        scanf("%d%d", &x, &y);
        edge[x][y] = 1; edge[y][x] = 1;
    }

    clear();
    dfs(0);
    printf("\n");

    bfs(0);
    printf("\n");

    int del;
    scanf("%d", &del);
    for(int i = 0; i < n_ver; i++) {
        if(edge[del][i]) {
            edge[del][i] = 0; edge[i][del] = 0;
        }
    }

    clear();
    dfs(0);
    printf("\n");

    bfs(0);
    printf("\n");

    return 0;
}