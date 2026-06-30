#include <stdio.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <ctype.h>
typedef struct {
    int cnt;
    char word[1000];
}wordfre;

wordfre dic[10000];
int len = 0;
char tmp[1000];

int cmp(const void *a, const void *b) {
    const wordfre *x = (const wordfre *)a;
    const wordfre *y = (const wordfre *)b;
    return strcmp(x -> word, y -> word);
}

int main(){

    FILE *fin;
    /* 打开输入文件 */
    fin = fopen("article.txt", "r");
    /* 获取文件大小 */
    fseek(fin, 0, SEEK_END);
    int filesize = ftell(fin);
    rewind(fin);
    /* 读入整个文件内容 */
    char* content = (char *)malloc(filesize + 1);
    fread(content, 1, filesize, fin);
    content[filesize] = '\0';
    fclose(fin);
    
    int i = 0;
    while(content[i] != '\0') {
        if(isalpha(content[i])) {
            tmp[0] = '\0'; int start = i;
            while(isalpha(content[i])) {
                tmp[i - start] = tolower(content[i]);
                i++;
            }
            tmp[i - start] = '\0';
            int flag = 0;
            for(int j = 0; j < len; j++) {
                if(strcmp(tmp, dic[j].word) == 0) {
                    dic[j].cnt++;
                    flag = 1;
                    break;
                }
            }
            if(flag == 0) {
                strcpy(dic[len].word, tmp);
                dic[len++].cnt = 1; 
            }
        }else {
            i++;
        }
    }

    qsort(dic, len, sizeof(wordfre), cmp);
    for(int i = 0; i < len; i++) {
        printf("%s %d\n", dic[i].word, dic[i].cnt);
    }
    return 0;
}