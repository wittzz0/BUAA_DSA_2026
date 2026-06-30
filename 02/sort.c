#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef struct peoples{
    char name[30];
    char num[12];
    int cnt;
}people;
people dir[105];

int cmp(const void *a, const void *b) {
    const people *personA = (const people *)a;
    const people *personB = (const people *)b;
    return strcmp(personA -> name, personB -> name);
}

char str1[30], str2[12], buff[100];

int main(){
    int n;
    scanf("%d",&n);
    for(int i = 0; i < n; i++){

        scanf("%s", str1);
        scanf("%s", str2);
        getchar();

        int flag = 0;
        for(int j = 0; j < i; j++){
            if(strcmp(str1, dir[j].name) == 0){
                if(strcmp(str2, dir[j].num) == 0){
                    flag = 1; break;
                }
                buff[0] = '\0';
                sprintf(buff, "_%d", ++(dir[j].cnt));
                strcat(str1, buff);
                break;
            }
        }
        if(flag) continue;
        strcpy(dir[i].name, str1);
        strcpy(dir[i].num, str2);
        dir[i].cnt = 0;
    }

    qsort(dir, n, sizeof(people), cmp);

    for(int i = 0; i < n; i++){
        printf("%s %s\n", dir[i].name, dir[i].num);
    }
    return 0;
}