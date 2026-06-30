#include <stdio.h>

int form[100000][2];
int total = 0, res = 0;

void del(int pos) {
    total--;
    for(int i = pos; i < total; i++) {
        form[i][0] = form[i + 1][0];
        form[i][1] = form[i + 1][1];
    }
}

void add(int pos, int a, int b) {
    total++;
    for(int i = total - 1; i > pos; i--) {
        form[i][0] = form[i - 1][0];
        form[i][1] = form[i - 1][1];
    }
    form[pos][0] = a;
    form[pos][1] = b;
}

int main() {
    
    int a, b;
    scanf("%d%d", &a, &b);
    form[0][0] = a, form[0][1] = b;
    total++;

    scanf("%d%d", &a, &b);
    while(a != 0 || b != -1) {
        int i = 0;
        while(i < total) {
            res++;
            if(form[i][1] <= b) break;
            i++;
        }
        if(i == total) {
            add(total, a, b);
        }else {
            if(form[i][1] == b) {
                form[i][0] += a;
                if(form[i][0] == 0) del(i);
            }else {
                add(i, a, b);
            }
        }

        scanf("%d%d", &a, &b);
    }

    for(int i = 0; i < total; i++) {
        printf("%d %d\n", form[i][0], form[i][1]);
    }
    printf("%d", res);
    return 0;
}