#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int number;     // 学号
    char name[25];  // 姓名
    int seat;       // 座位号
} Student;

Student stu[105];

int cmpSeat(const void *p1, const void *p2) {
    const Student *a = (const Student *)p1;
    const Student *b = (const Student *)p2;

    if (a->seat != b->seat)
        return a->seat < b->seat ? -1 : 1;

    if (a->number != b->number)
        return a->number < b->number ? -1 : 1;

    return 0;
}

int cmpNumber(const void *p1, const void *p2) {
    const Student *a = (const Student *)p1;
    const Student *b = (const Student *)p2;

    if (a->number != b->number)
        return a->number < b->number ? -1 : 1;

    return 0;
}

int countDuplicate(Student a[], int n) {
    int cnt = 0;
    int i = 0;

    while (i < n) {
        int j = i + 1;
        while (j < n && a[j].seat == a[i].seat)
            j++;

        cnt += j - i - 1;
        i = j;
    }

    return cnt;
}

int main(void)
{
    int n;
    if (scanf("%d", &n) != 1) return 0;

    FILE *fin = fopen("in.txt", "r");
    FILE *fout = fopen("out.txt", "w");
    if (fin == NULL || fout == NULL) {
        if (fin) fclose(fin);
        if (fout) fclose(fout);
        return 0;
    }

    for (int i = 0; i < n; i++) {
        fscanf(fin, "%d %24s %d", &stu[i].number, stu[i].name, &stu[i].seat);
    }
    fclose(fin);

    /* 第1步：按座位号排序，座位相同按学号排序 */
    qsort(stu, n, sizeof(Student), cmpSeat);

    /*
     * 第2步：补漏排座位。
     * 仍然重号的学生会在第3步被安排到表尾，因此补漏阶段只补到
     * N - 重号人数。补漏后重号人数可能变化，需要重新排序后再检查。
     */
    while (1) {
        int dup_cnt = countDuplicate(stu, n);
        int limit = n - dup_cnt;
        int M = stu[n - 1].seat;
        int Q = (M < limit) ? M : limit;
        int present[105] = {0};
        int gaps[105];
        int gap_cnt = 0;

        for (int i = 0; i < n; i++) {
            if (stu[i].seat >= 1 && stu[i].seat <= Q)
                present[stu[i].seat] = 1;
        }

        for (int seat = 1; seat <= Q; seat++) {
            if (!present[seat])
                gaps[gap_cnt++] = seat;
        }

        if (gap_cnt == 0)
            break;

        /* 将空缺座位从T2最后一个学生开始依次向前设置 */
        for (int i = 0; i < gap_cnt; i++) {
            stu[n - 1 - i].seat = gaps[i];
        }

        qsort(stu, n, sizeof(Student), cmpSeat);
    }

    /* 第3步：处理重号，将重号中学号较大的学生依次改为 m+1, m+2... */
    int next_seat = stu[n - 1].seat + 1;
    int i = 0;
    while (i < n)
    {
        int j = i + 1;
        while (j < n && stu[j].seat == stu[i].seat)
            j++;

        /* 同一座位号的后面那些学生，都是“学号较大”的重复者 */
        for (int k = i + 1; k < j; k++)
        {
            stu[k].seat = next_seat++;
        }

        i = j;
    }

    /* 第4步：按学号排序并输出 */
    qsort(stu, n, sizeof(Student), cmpNumber);

    for (int i = 0; i < n; i++) {
        fprintf(fout, "%d %s %d\n", stu[i].number, stu[i].name, stu[i].seat);
    }

    fclose(fout);
    return 0;
}
