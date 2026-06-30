#include <stdio.h>
#include <string.h>
#include <stdlib.h>

char pivot[20];
char str[20][20];
int dis[20][2];

int hdis(char* sa, char* sb) {
    int res = 0;
    for(int i = 0; sa[i] != '\0'; i++) {
        if(sa[i] != sb[i]) res++;
    }
    return res;
}

int cmp(const void* a,const void* b) {
    int* x = (int *)a;
    int* y = (int *)b;
    if(x[1] == y[1]) {
        return strcmp(str[x[0]], str[y[0]]) > 0 ? 1 : -1;
    }
    return x[1] > y[1] ? 1 : -1;
}

int main() {
    int n;
    scanf("%d", &n);

    scanf("%s", pivot);
    for(int i = 0; i < n - 1; i++) {
        scanf("%s", str[i]);
        dis[i][1] = hdis(pivot, str[i]);
        dis[i][0] = i;
    }
    
    qsort(dis, n - 1, sizeof(int[2]), cmp);

    for(int i = 0; i < n - 1; i++) {
        printf("%s %s %d\n", pivot, str[dis[i][0]], dis[i][1]);
    }

    return 0; 
}