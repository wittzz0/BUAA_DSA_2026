#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <ctype.h>

char tree[10000][1000];
char tmp[1000];
int cnt[10000];

void printtree(int root) {
    if(cnt[root] == 0) return;
    root <<= 1;
    if(cnt[root] != 0) printtree(root);
    printf("%s %d\n", tree[root >> 1], cnt[root >> 1]);
    if(cnt[root + 1] != 0) printtree(root + 1);
}

int main() {
    FILE *fin;
    fin = fopen("article.txt", "r");

    fseek(fin, 0, SEEK_END);
    int filesize = ftell(fin);
    rewind(fin);
    
    char* content = (char *)malloc(filesize + 1);
    fread(content, 1, filesize, fin);
    content[filesize] = '\0';
    fclose(fin);
    
    int i = 0;
    while(content[i] != '\0' && isalpha(content[i]) == 0) i++;

    while(content[i] != '\0') {
        strcpy(tmp, "\0");
        int j = 0;
        while(isalpha(content[i])) {
            tmp[j++] = tolower(content[i++]);
        }
        tmp[j] = '\0';
        
        j = 1;
        while(tree[j][0] != '\0') {
            int flag = strcmp(tree[j], tmp);
            if(flag == 0) {
                break;
            }else {
                j = flag > 0 ? j * 2 : j * 2 + 1;
            }
        }
        strcpy(tree[j], tmp);
        cnt[j]++;

        while(content[i] != '\0' && isalpha(content[i]) == 0) i++;
    }

    for(int i = 1; i < 8 && cnt[i] > 0; i = i * 2 + 1) {
        printf("%s ", tree[i]);
    }
    printf("\n");

    printtree(1);
    return 0;
}