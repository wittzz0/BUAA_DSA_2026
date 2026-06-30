#include <stdio.h>
#include <math.h>
#include <stdlib.h>

typedef struct {
    int sx, sy, ex, ey, cnt;
}line;
line seg[105];
line res[105];
int len = 0;

int cmp(const void* a,const void* b) {
	const line *x = (const line *)a;
	const line *y = (const line *)b;
	if (x -> sx > y -> sx) return 1;
	if (x -> sx < y -> sx) return -1;
	return 0;
}

void swap(int *a,int *b) {
    int tmp = *a;
    *a = *b;
    *b = tmp;
}

int main(){
    int n, x0, y0, x1, y1;
    scanf("%d",&n);
    for(int i = 0; i < n; i++) {
        scanf("%d %d %d %d", &x0, &y0, &x1, &y1);
        if(x0 > x1){swap(&x0, &x1); swap(&y0, &y1);}
        seg[i].sx = x0, seg[i].sy = y0, seg[i].ex = x1, seg[i].ey = y1;
    }
    qsort(seg, n, sizeof(line), cmp);
    for(int i = 0; i < n; i++) {
        int j = 0;
        while(j < len && (res[j].ex != seg[i].sx || res[j].ey != seg[i].sy)) j++;
        if(j < len) {
            res[j].ex = seg[i].ex, res[j].ey = seg[i].ey;
            res[j].cnt++;
        }else {
            res[len] = seg[i];
            res[len].cnt = 1;
            len++;
        }
    }
    int ans = 0;
    for(int i = 0; i < len; i++) {
        if(res[i].cnt > res[ans].cnt) ans = i;
    }
    printf("%d %d %d", res[ans].cnt, res[ans].sx, res[ans].sy);
    return 0;
}