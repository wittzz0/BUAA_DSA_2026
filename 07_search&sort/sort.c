#include <stdio.h>
#include <stdlib.h>

#define MAXN 105
typedef int sortElemType;

int nums[MAXN];
int cmpCnt = 0;

// 通用字节交换函数：交换地址 a 和 b 开始的 size 个字节
static void swap_bytes(void *a, void *b, size_t size) {
    char *p = (char *)a;
    char *q = (char *)b;
    for (size_t i = 0; i < size; ++i) {
        char temp = p[i];
        p[i] = q[i];
        q[i] = temp;
    }
}

int cmp_asc(const void *a, const void *b) {
    const sortElemType *rowA = (const sortElemType *)a;
    const sortElemType *rowB = (const sortElemType *)b;
    
    if (rowA[0] < rowB[0]) return -1;
    if (rowA[0] > rowB[0]) return 1;
    return 0;
}

// 冒泡排序
void bubble_sort(void *base, size_t n, size_t size, int (*cmp)(const void *, const void *)) {
    if (n < 2) return;
    char *arr = (char *)base;
    
    for (size_t i = 0; i < n - 1; ++i) {
        int swapped = 0;
        for (size_t j = 0; j < n - 1 - i; ++j) {
            // arr + j*size 计算出第 j 个元素的内存起始地址
            cmpCnt++;
            if (cmp(arr + j * size, arr + (j + 1) * size) > 0) {
                swap_bytes(arr + j * size, arr + (j + 1) * size, size);
                swapped = 1;
            }
        }
        if (!swapped) break; // 如果没有发生交换，说明已经有序，提前结束
    }
}

// 选择排序
void selection_sort(void *base, size_t n, size_t size, int (*cmp)(const void *, const void *)) {
    if (n < 2) return;
    char *arr = (char *)base;
    
    for (size_t i = 0; i < n - 1; ++i) {
        size_t min_idx = i;
        for (size_t j = i + 1; j < n; ++j) {
            cmpCnt++;
            if (cmp(arr + j * size, arr + min_idx * size) < 0) {
                min_idx = j;
            }
        }
        if (min_idx != i) {
            swap_bytes(arr + i * size, arr + min_idx * size, size);
        }
    }
}

// 堆排序
// 堆排序的向下调整过程 (迭代写法，防止深度递归带来的栈溢出风险)
static void heapify(char *arr, size_t n, size_t i, size_t size, int (*cmp)(const void *, const void *)) {
    size_t j;
    // 使用变长数组(VLA)在栈上分配一个大小为 size 的临时空间来保存根节点的值
    char temp_val[size]; 
    
    // 1. 将原根节点的值完整拷贝到临时变量中 (等价于 temp = k[i])
    for(size_t k = 0; k < size; k++) {
        temp_val[k] = arr[i * size + k];
    }
    
    j = 2 * i + 1;

    while(j < n) {
        if(j < n - 1 && cmp(arr + j * size, arr + (j + 1) * size) < 0) {
            j++;
        }
        cmpCnt++; // 记录 temp 与子节点的比较次数
        
        // 2. 这里必须使用保存的 temp_val 去做比较，而不是已经被覆盖的原数组位置
        if(cmp(temp_val, arr + j * size) >= 0) {
            break;
        }
        for(size_t k = 0; k < size; k++) {
            arr[(j - 1) / 2 * size + k] = arr[j * size + k];
        }
        j = 2 * j + 1;
    }
    
    // 3. 将之前保存的值放入最终位置 (等价于 k[(j-1)/2] = temp)
    for(size_t k = 0; k < size; k++) {
        arr[(j - 1) / 2 * size + k] = temp_val[k];
    }
}

void heap_sort(void *base, size_t n, size_t size, int (*cmp)(const void *, const void *)) {
    if (n < 2) return;
    char *arr = (char *)base;
    
    // 1. 建初堆 (注意 size_t 是无符号整数，循环条件使用 i > 0 配合 i - 1 避免下溢出)
    for (size_t i = n / 2; i > 0; i--) {
        heapify(arr, n, i - 1, size, cmp);
    }
    
    // 2. 将堆顶元素(最大值)移到数组末尾，并重新调整堆
    for (size_t i = n - 1; i > 0; i--) {
        swap_bytes(arr, arr + i * size, size);
        heapify(arr, i, 0, size, cmp);
    }
}

// 快速排序的递归辅助函数 (使用指针滑动代替下标)
static void quick_sort_recursive(char *low, char *high, size_t size, int (*cmp)(const void *, const void *)) {
    // 递归终止条件：当左指针等于或超过右指针时结束
    if (low >= high) return;

    char *pivot = low;  // 以当前区间的【最左端】元素为基准
    char *i = low;

    for(i = low + size; i <= high; i += size) {
        cmpCnt++;
        if(cmp(i, low) < 0) {
            pivot += size;
            swap_bytes(i, pivot, size);
        }
    }
    if(pivot != low) {
        swap_bytes(low, pivot, size);
    }

    // 递归处理左半部分 (如果 i 还在 low 右侧)，注意不包含基准
    if (pivot > low) {
        quick_sort_recursive(low, pivot - size, size, cmp);
    }
    // 递归处理右半部分 (如果 i 还在 high 左侧)，注意不包含基准
    if (pivot < high) {
        quick_sort_recursive(pivot + size, high, size, cmp);
    }
}
// 快速排序主调函数
void quick_sort(void *base, size_t n, size_t size, int (*cmp)(const void *, const void *)) {
    if (n < 2) return;
    char *arr = (char *)base;
    
    // 传入首元素指针和尾元素指针
    quick_sort_recursive(arr, arr + (n - 1) * size, size, cmp);
}

// 归并排序的递归辅助函数
static void merge_sort_recursive(char *arr, char *temp, size_t left, size_t right, size_t size, int (*cmp)(const void *, const void *)) {
    if (left >= right) return;

    size_t mid = left + (right - left) / 2; // 防溢出的中间点求法
    
    // 分治：递归排序左右两半
    merge_sort_recursive(arr, temp, left, mid, size, cmp);
    merge_sort_recursive(arr, temp, mid + 1, right, size, cmp);

    // 治：合并两个有序序列
    size_t i = left;       // 左半部分起始游标
    size_t j = mid + 1;    // 右半部分起始游标
    size_t k = left;       // 临时数组起始游标

    while (i <= mid && j <= right) {
        // 判断左边元素是否小于等于右边元素
        cmpCnt++;
        if (cmp(arr + i * size, arr + j * size) <= 0) {
            // 逐字节将元素拷贝至 temp 数组
            for (size_t byte = 0; byte < size; ++byte) {
                *(temp + k * size + byte) = *(arr + i * size + byte);
            }
            i++;
        } else {
            for (size_t byte = 0; byte < size; ++byte) {
                *(temp + k * size + byte) = *(arr + j * size + byte);
            }
            j++;
        }
        k++;
    }

    // 扫尾处理：左半部分有剩余
    while (i <= mid) {
        for (size_t byte = 0; byte < size; ++byte) {
            *(temp + k * size + byte) = *(arr + i * size + byte);
        }
        i++; k++;
    }

    // 扫尾处理：右半部分有剩余
    while (j <= right) {
        for (size_t byte = 0; byte < size; ++byte) {
            *(temp + k * size + byte) = *(arr + j * size + byte);
        }
        j++; k++;
    }

    // 将本轮排好序的 temp 区间写回到原数组 arr 中
    for (size_t p = left; p <= right; ++p) {
        for (size_t byte = 0; byte < size; ++byte) {
            *(arr + p * size + byte) = *(temp + p * size + byte);
        }
    }
}
// 归并排序主调函数
void merge_sort(void *base, size_t n, size_t size, int (*cmp)(const void *, const void *)) {
    if (n < 2) return;
    char *arr = (char *)base;
    
    // 动态分配一块能装下 n 个 size 大小元素的临时内存
    char *temp = (char *)malloc(n * size);
    if (temp == NULL) {
        // 考试或工程中，良好的习惯是处理 malloc 失败的情况
        return; 
    }

    // 启动归并排序递归
    merge_sort_recursive(arr, temp, 0, n - 1, size, cmp);
    // 务必释放内存，防止内存泄漏
    free(temp);
}

int main() {
    int n, type;
    scanf("%d%d", &n, &type);
    
    for(int i = 0; i < n; i++) {
        scanf("%d", &nums[i]);
    }

    if(type == 1) {
        selection_sort(nums, n, sizeof(sortElemType), cmp_asc);
    }else if(type == 2) {
        bubble_sort(nums, n, sizeof(sortElemType), cmp_asc);
    }else if(type == 3) {
        heap_sort(nums, n, sizeof(sortElemType), cmp_asc);
    }else if(type == 4) {
        merge_sort(nums, n, sizeof(sortElemType), cmp_asc);
    }else {
        quick_sort(nums, n, sizeof(sortElemType), cmp_asc);
    }

    for(int i = 0; i < n; i++) {
        printf("%d ", nums[i]);
    }
    printf("\n%d", cmpCnt);
    return 0;
}