#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef struct {
    char name[25];
    int id;
    int time;
}Student;

Student student[105];
int cnt = 0;

int structcmp(const void *a, const void *b) {
    const Student *x = (const Student *)a;
    const Student *y = (const Student *)b;
    if(x->time == y->time) return x->id > y->id;
    else return x->time < y->time;
}

int main() {
    int n;
    scanf("%d", &n);
    
    for(int i = 0; i < n; i++) {
        int id, time;
        char name[25];
        scanf("%d%s%d", &id, name, &time);
        
        int j = 0;
        while(j < cnt && student[j].id != id) j++;
        if(j == cnt) {
            student[cnt].id = id;
            student[cnt].time = 0;
            strcpy(student[cnt].name, name);
            cnt++;
        }

        student[j].time += time;
    }

    qsort(student, cnt, sizeof(Student), structcmp);

    for(int i = 0; i < cnt; i++) {
        printf("%d %s %d\n", student[i].id, student[i].name, student[i].time);
    }
    return 0;
}