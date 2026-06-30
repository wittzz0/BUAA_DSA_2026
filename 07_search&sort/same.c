#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef struct {
    char id[15];
    int start, end;
    char station;
}Number;

Number nums[1005];
int vis[1005];
int ans[1005];
int cnt = 0;

int structcmp(const void *a, const void *b) {
    int x = *(int *)a;
    int y = *(int *)b;
    int cmp = strcmp(nums[x].id, nums[y].id);
    if(cmp == 0) return nums[x].station > nums[y].station;
    else return cmp;
}

int main() {
    int n;
    scanf("%d", &n);

    char tar[15];
    for(int i = 0; i < n; i++) {
        scanf("%s %c %d%d\n", nums[i].id, &nums[i].station, &nums[i].start, &nums[i].end);
    }

    scanf("%s", tar);
    for(int i = 0; i < n; i++) {
        if(strcmp(nums[i].id, tar) == 0) {

            char station = nums[i].station;
            int left = nums[i].start, right = nums[i].end;

            for(int j = 0; j < n; j++) {
                if(!vis[j] && nums[j].station == station && strcmp(nums[j].id, tar) != 0) {
                    int start = nums[j].start, end = nums[j].end;
                    if(start <= right && end >= left) {
                        ans[cnt++] = j;
                        vis[j] = 1;
                    }
                }
            }
        }
    }

    qsort(ans, cnt, sizeof(int), structcmp);

    for(int i = 0; i < cnt; i++) {
        if (i > 0 && strcmp(nums[ans[i]].id, nums[ans[i-1]].id) == 0 && nums[ans[i]].station == nums[ans[i-1]].station) {
            continue;
        }
        printf("%s %c\n", nums[ans[i]].id, nums[ans[i]].station);
    }
    return 0;
}