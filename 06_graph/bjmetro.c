#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <limits.h>

typedef struct {
    char name[30];
    int route[17];
} stationNode;

stationNode station[1005];
int stationCnt;
int edge[1005][1005][2];
int vis[1005];
int from[1005];
int dis[1005];
int road[1005];
int top = 0;

void getEdge(int u, int v, int route) {
    edge[u][v][0] = 1; edge[u][v][1] = route;
    edge[v][u][0] = 1; edge[v][u][1] = route;
}

int getStation(char stationName[], int route, int stationType, int last) {
    int res = -1;
    if(stationType == 0) {
        strcpy(station[stationCnt].name, stationName);
        station[stationCnt].route[route] = 1;
        res = stationCnt++;
    }else {
        int i = 0;
        while(i < stationCnt && strcmp(station[i].name, stationName) != 0) i++;
        if(i == stationCnt) {
            strcpy(station[i].name, stationName);
            stationCnt++;
        }
        station[i].route[route] = 1;
        res = i;
    }
    if(last != -1) {
        getEdge(last, res, route);
    }
    return res;
}

int main() {
    FILE *fin;
    fin = fopen("bgstations.txt", "r");
    int n;

    fscanf(fin, "%d", &n);
    for(int i = 0; i < n; i++) {
        int routeId, nStation, type;
        char str[30];
        fscanf(fin, "%d%d", &routeId, &nStation);
        int lastStation = -1;
        for(int j = 0; j < nStation; j++) {
            fscanf(fin, "%s%d\n", str, &type);
            lastStation = getStation(str, routeId, type, lastStation);
        }
    }

    int sta = -1, des = -1;
    char start[30], destination[30];
    scanf("%s\n%s", start, destination);

    int flag1 = 0, flag2 = 0;
    for(int i = 0; i < stationCnt; i++) {
        if(flag1 == 0 && strcmp(start, station[i].name) == 0) sta = i, flag1 = 1;
        if(flag2 == 0 && strcmp(destination, station[i].name) == 0) des = i, flag2 = 1;
    }
    
    for(int i = 0; i < stationCnt; i++) {
        if(i != sta) dis[i] = INT_MAX;
    }

    for(int i = 0; i < stationCnt; i++){
        int cur = -1, minDis = INT_MAX;
        for(int j = 0; j < stationCnt; j++) {
            if(!vis[j] && dis[j] < minDis)
                minDis = dis[j], cur = j;
        }

        vis[cur] = 1;
        for(int j = 0; j < stationCnt; j++) {
            if(!vis[j] && edge[cur][j][0] && dis[cur] + 1 < dis[j]) {
                dis[j] = dis[cur] + 1;
                from[j] = cur;
            }
        }
    }

    for(int i = des; i != sta; i = from[i]) {
        road[top++] = i;
    }
    road[top++] = sta;

    for (int i = 0; i < top / 2; i++) {
        int temp = road[i];
        road[i] = road[top - 1 - i];
        road[top - 1 - i] = temp;
    }

    printf("%s", station[road[0]].name);

    int curRoute = edge[road[0]][road[1]][1];
    int curStation = 1;

    for (int i = 1; i < top - 1; i++) {
        int nexRoute = edge[road[i]][road[i + 1]][1];
        if (nexRoute != curRoute) {
            printf("-%d(%d)-%s", curRoute, curStation, station[road[i]].name);
            curRoute = nexRoute;
            curStation = 1;
        } else {
            curStation++;
        }
    }
    printf("-%d(%d)-%s\n", curRoute, curStation, station[road[top - 1]].name);
    return 0;
}