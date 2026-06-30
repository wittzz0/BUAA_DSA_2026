#include <stdio.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
int map[20][20];
int dirx[4] = {1, 0, 1, 1};
int diry[4] = {-1, 1, 1, 0};
int judge(int x, int y){
    int val = map[x][y], dx, dy, flag;
    for(int i = 0; i < 4; i++){
        dx = dirx[i], dy = diry[i], flag = 1;
        if(x + dx * 3 < 1 || x + dx * 3 > 19 || y + dy * 3 > 19) continue;
        for(int j = 1; j < 4; j++){
            if(map[x + j * dx][y + j * dy] != val){
                flag = 0;
                break;
            }
        }
        if(flag){
            int x1 = x - dx, y1 = y - dy;
            if(x1 > 0 && x1 < 20 && y1 > 0 && y1 < 20 && map[x1][y1] == 0) return 1;
            x1 = x + 4 * dx, y1 = y + 4 * dy;
            if(x1 > 0 && x1 < 20 && y1 > 0 && y1 < 20 && map[x1][y1] == 0) return 1;
        }
    }
    return 0;
}
int main(){
    for(int i = 1; i <= 19; i++){
        for(int j = 1; j <= 19; j++){
            scanf("%d", &map[i][j]);
        }
    }
    for(int i = 1; i <= 19; i++){
        for(int j = 1; j <= 19; j++){
            if(map[i][j] != 0 && judge(i, j)){
                printf("%d:%d,%d\n", map[i][j], i, j);
                return 0;
            }
        }
    }
    printf("No\n");
    return 0;
}