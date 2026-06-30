#include <stdio.h>
#include <math.h>

int tree[1000000];
int vis[1000000];

void pleaf(int cur) {
    cur *= 2;
    if(vis[cur] == 0 && vis[cur + 1] == 0) {
        printf("%d %d\n", tree[cur / 2], (int) log2(cur));
        return;
    }
    if(vis[cur]) pleaf(cur);
    if(vis[cur + 1]) pleaf(cur + 1);
}

int main() {
    int n, x;
    scanf("%d", &n);

    for(int i = 0; i < n; i++) {
        scanf("%d", &x);

        int j = 1;
        while(j < 1000000 && vis[j] == 1) {
            j = x < tree[j] ? (2 * j) : (2 * j + 1);
        }
        tree[j] = x; vis[j] = 1;
    }

    pleaf(1);
    return 0;
}