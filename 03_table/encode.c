#include <stdio.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
char key[40];
int vis[127];
int circle[95];
int len = 0;
char dic[127];
int main(){

    fgets(key, 40, stdin);
    for(int i = 0; key[i] != '\n' && key[i] != '\0'; i++) {
        int tmp = (int) key[i];
        if(vis[tmp] == 0) {
            circle[len++] = tmp;
            vis[tmp] = 1;
        }
    }
    for(int i = 32; i < 127; i++) {
        if(vis[i] == 0) {
            circle[len++] = i;
            vis[i] = 1;
        }
    }

    char first = circle[0];
    for(int i = 0; i < 127; i++) {
        vis[i] = 0;
    }
    int total = 95, cur = 0;
    while(total) {
        int tmp = circle[cur];
        vis[tmp] = 1; total--;
        if(total == 0) {
            dic[tmp] = first;
            break;
        }
        int steps = tmp;
        while(steps) {
            cur = (cur + 1) % 95;
            if(vis[circle[cur]] == 0) steps--;
        }
        dic[tmp] = (char) circle[cur];
    }

    FILE *fin, *fout;
    /* 打开输入文件 */
    fin = fopen("in.txt", "r");
    /* 打开输出文件 */
    fout = fopen("in_crpyt.txt", "w");
    /* 获取文件大小 */
    fseek(fin, 0, SEEK_END);
    int filesize = ftell(fin);
    rewind(fin);
    /* 读入整个文件内容 */
    char* content = (char *)malloc(filesize + 1);
    fread(content, 1, filesize, fin);
    content[filesize] = '\0';
    fclose(fin);

    /* 写入内容 */
    for(int i = 0; i < filesize; i++) {
        int tmp = content[i];
        if(tmp >= 32 && tmp <= 126) content[i] = dic[tmp];
    }
    fputs(content, fout);
    fclose(fout);

    return 0;
}