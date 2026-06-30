#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

/* 去掉字符串末尾的换行符 */
void remove_newline(char *s) {
    int len = strlen(s);
    if (len > 0 && s[len - 1] == '\n') {
        s[len - 1] = '\0';
    }
}

/* 比较 text[pos...pos+len-1] 与 pat 是否大小写无关相等 */
int match_ignore_case(const char *text, int pos, const char *pat, int len) {
    int i;
    for (i = 0; i < len; i++) {
        if (tolower((unsigned char)text[pos + i]) !=
            tolower((unsigned char)pat[i])) {
            return 0;
        }
    }
    return 1;
}

int main() {
    FILE *fin, *fout;
    char oldstr[1000], newstr[1000];
    char *content;
    long filesize;
    int oldlen, newlen, i;

    /* 读入待替换字符串和替换字符串 */
    fgets(oldstr, sizeof(oldstr), stdin);
    fgets(newstr, sizeof(newstr), stdin);

    remove_newline(oldstr);
    remove_newline(newstr);

    oldlen = strlen(oldstr);
    newlen = strlen(newstr);

    /* 打开输入文件 */
    fin = fopen("filein.txt", "r");

    /* 获取文件大小 */
    fseek(fin, 0, SEEK_END);
    filesize = ftell(fin);
    rewind(fin);

    /* 读入整个文件内容 */
    content = (char *)malloc(filesize + 1);

    fread(content, 1, filesize, fin);
    content[filesize] = '\0';
    fclose(fin);

    /* 打开输出文件 */
    fout = fopen("fileout.txt", "w");
    if (fout == NULL) {
        free(content);
        return 0;
    }

    /* 逐字符处理并替换 */
    for (i = 0; i < filesize; ) {
        if (oldlen > 0 && i + oldlen <= filesize &&
            match_ignore_case(content, i, oldstr, oldlen)) {
            fputs(newstr, fout);
            i += oldlen;
        } else {
            fputc(content[i], fout);
            i++;
        }
    }

    fclose(fout);
    free(content);

    return 0;
}