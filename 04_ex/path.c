#include <stdio.h>
#include <string.h>
#include <stdlib.h>
int stack[1005][2];
int top = 0;

int main() {
    int cur_dir, cur_dis;

    scanf("%d-%d", &cur_dir, &cur_dis);
    stack[top][0] = cur_dir;
    stack[top++][1] = cur_dis;

    scanf("%d-%d", &cur_dir, &cur_dis);
    while(cur_dir != 0) {
        int last_dir = stack[top - 1][0];
        if(cur_dir == last_dir) {
            stack[top - 1][1] += cur_dis;
        }else if(cur_dir + last_dir == 3 || cur_dir + last_dir == 7) {
            int delta = stack[top -1][1] - cur_dis;
            if(delta == 0) {
                top--;
            }else {
                stack[top - 1][0] = delta > 0 ? last_dir : cur_dir;
                stack[top - 1][1] = delta > 0 ? delta : -delta;
            }
        }else {
            stack[top][0] = cur_dir;
            stack[top++][1] = cur_dis;
        }
        scanf("%d-%d", &cur_dir, &cur_dis);
    }

    for(int i = top - 1; i >= 0; i--) {
        int dir = stack[i][0];
        dir = dir < 3 ? 3 - dir : 7 - dir;
        printf("%d-%d ", dir, stack[i][1]);
    }
    return 0;
}