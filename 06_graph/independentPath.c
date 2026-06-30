#include <stdio.h>
#include <stdlib.h>

int n_ver, n_edge;
int edge[1005][2];

int res[1005];
int top = 0;
int vis[1005];

void pathdfs(int cur_ver) {
    if(cur_ver == n_ver - 1) {
        for(int i = 0; i < top; i++) {
            printf("%d ", res[i]);
        }
        printf("\n");
        return;
    }

    for(int i = 0; i < 1000; i++) {
        
        int next_ver = -1;
        if(edge[i][0] == cur_ver && vis[edge[i][1]] == 0) {
            next_ver = edge[i][1];
        } else if(edge[i][1] == cur_ver && vis[edge[i][0]] == 0) {
            next_ver = edge[i][0];
        }

        if(next_ver != -1) {
            vis[next_ver] = 1;
            res[top++] = i;

            pathdfs(next_ver);

            top--;
            vis[next_ver] = 0;
        }
    }

    return;
}

int main() {

    scanf("%d%d", &n_ver, &n_edge);
    for(int i = 0; i < n_edge; i++) {
        int a, b, c;
        scanf("%d%d%d", &a, &b, &c);
        edge[a][0] = b; edge[a][1] = c;
    }
    
    vis[0] = 1;
    pathdfs(0);

    return 0;
}