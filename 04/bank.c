#include <stdio.h>

int window[6] = {-1, -1, -1, -1, -1, -1};
int cur_open = 3, cur_free = 3, cur_time;
int batch[1000];
int customers[1000][3];
int front = 1, back = 1;

void refresh_serving() {
    for(int i = 1; i <= 5; i++) {
        int tmp = window[i];

        if(tmp > 0) {
            customers[tmp][1]--;

            if(customers[tmp][1] == 0) {
                cur_free++;
                window[i] = -1;
            }
        }
    }
}

void add_window() {
    while((back - front) / cur_open >= 7 && cur_open < 5) {
        cur_open++; cur_free++;
    }
}
void reduce_window() {
    while((back - front) / cur_open < 7 && cur_free > 0 && cur_open > 3) {
        cur_open--; cur_free--;
    }
}

void reduce_waiting() {
    while(cur_free > 0 && front < back) {
        int i = 1;
        while(i <= 5 && window[i] != -1) i++;

        window[i] = front;
        customers[front][2] = cur_time - customers[front][0];
        front++; cur_free--;
    }
}

int main() {

    int n;
    scanf("%d", &n);
    for(int i = 1; i <= n; i++) scanf("%d", &batch[i]);

    for(cur_time = 1; cur_time <= n; cur_time++) {
        for(int j = 1; j <= batch[cur_time]; j++) {
            scanf("%d", &customers[back][1]);
            customers[back++][0] = cur_time;
        }
        
        refresh_serving();
        reduce_window();
        add_window();
        reduce_waiting();
    }

    while(front < back) {
        refresh_serving();
        reduce_window();
        reduce_waiting();
        cur_time++;
    }

    for(int i = 1; i < back; i++) {
        printf("%d : %d\n", i, customers[i][2]);
    }
    return 0;
}