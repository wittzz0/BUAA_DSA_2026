#include <stdio.h>
#include <stdlib.h>

// 定义边结构体
typedef struct {
    int id;
    int u;
    int v;
    int weight;
} Edge;

// 定义并查集结构
int parent[100005];

// 并查集：查找根节点（带路径压缩）
int find(int i) {
    if (parent[i] == i)
        return i;
    return parent[i] = find(parent[i]);
}

// 并查集：合并两个集合
void unite(int i, int j) {
    int root_i = find(i);
    int root_j = find(j);
    if (root_i != root_j) {
        parent[root_i] = root_j;
    }
}

// 用于 qsort 的比较函数：按边权重升序排序
int compareEdges(const void* a, const void* b) {
    Edge* e1 = (Edge*)a;
    Edge* e2 = (Edge*)b;
    return e1->weight - e2->weight;
}

// 用于输出结果的 ID 排序
int compareInts(const void* a, const void* b) {
    return (*(int*)a - *(int*)b);
}

int main() {
    int n, e;
    // 输入顶点数和边数
    if (scanf("%d %d", &n, &e) != 2) return 0;

    Edge* edges = (Edge*)malloc(e * sizeof(Edge));
    for (int i = 0; i < e; i++) {
        scanf("%d %d %d %d", &edges[i].id, &edges[i].u, &edges[i].v, &edges[i].weight);
    }

    // 初始化并查集
    for (int i = 0; i < n; i++) {
        parent[i] = i;
    }

    // Kruskal 算法第一步：按权重对所有边进行升序排序
    qsort(edges, e, sizeof(Edge), compareEdges);

    long long totalWeight = 0;
    int* resultIds = (int*)malloc(e * sizeof(int));
    int count = 0;

    // Kruskal 算法第二步：遍历排序后的边，若两点不连通则加入 MST
    for (int i = 0; i < e; i++) {
        if (find(edges[i].u) != find(edges[i].v)) {
            unite(edges[i].u, edges[i].v);
            totalWeight += edges[i].weight;
            resultIds[count] = edges[i].id;
            count++;
        }
    }

    // 输出最小总用料
    printf("%lld\n", totalWeight);

    // 对选中的边 ID 进行升序排序
    qsort(resultIds, count, sizeof(int), compareInts);

    // 输出所有选中的边 ID
    for (int i = 0; i < count; i++) {
        printf("%d%c", resultIds[i], (i == count - 1 ? '\n' : ' '));
    }

    // 释放内存
    free(edges);
    free(resultIds);

    return 0;
}
