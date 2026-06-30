#include <stdio.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

int stack[100];
int tp = 0;

int main(){

    int op, x;
    scanf("%d", &op);
    while(op != -1) {
        if(op == 1) {
            scanf("%d", &x);
            if(tp == 99) {
                printf("error ");
            }else {
                stack[tp++] = x;
            }
        }else {
            if(tp == 0) {
                printf("error ");
            }else {
                printf("%d ", stack[tp - 1]);
                tp--;
            }
        }
        scanf("%d", &op);
    }
    return 0;
}