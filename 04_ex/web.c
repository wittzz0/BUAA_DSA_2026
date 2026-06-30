#include <stdio.h>
#include <string.h>

typedef struct {
    char name[100];
    int cnt;
} website;

website web[1000];
int total = 0;

int cur_idx;
int back_stack[100], forward_stack[100];
int backtop = 0, forwardtop = 0;

int history[10000];
int his_len = 0;

char buff[100];

void create_web(const char* name) {
    strcpy(web[total].name, name);
    web[total].cnt = 0;
    total++;
}

int find_web(const char* name) {
    int i = 0;
    while (i < total && strcmp(web[i].name, name) != 0) {
        i++;
    }

    if (i == total) {
        create_web(name);
    }

    return i;
}

void get_site_name(const char* page, char* site) {
    int i = 0;
    while (page[i] != '\0' && page[i] != '/') {
        site[i] = page[i];
        i++;
    }
    site[i] = '\0';
}

void count_current_page() {
    char site[100];

    get_site_name(web[cur_idx].name, site);

    int idx = find_web(site);
    web[idx].cnt++;
}

void record_current_page() {
    history[his_len++] = cur_idx;
    count_current_page();
}

void visit_web(const char* name) {
    int idx = find_web(name);

    back_stack[backtop++] = cur_idx;
    cur_idx = idx;

    forwardtop = 0;

    record_current_page();
}

void goback() {
    if (backtop == 0) {
        return;
    }

    forward_stack[forwardtop++] = cur_idx;
    cur_idx = back_stack[--backtop];

    record_current_page();
}

void goforward() {
    if (forwardtop == 0) {
        return;
    }

    back_stack[backtop++] = cur_idx;
    cur_idx = forward_stack[--forwardtop];

    record_current_page();
}

int main() {
    cur_idx = find_web("www.baidu.com/");
    record_current_page();

    scanf("%s", buff);

    while (buff[0] != 'Q') {
        if (buff[0] == 'V') {
            scanf("%s", buff);

            // 去掉 "https://"
            visit_web(buff + 8);
        } else if (buff[0] == '<') {
            goback();
        } else if (buff[0] == '>') {
            goforward();
        }

        scanf("%s", buff);
    }

    int flag;
    scanf("%d", &flag);

    for (int i = 0; i < his_len; i++) {
        printf("https://%s\n", web[history[i]].name);
    }

    if (flag == 0) {
        int res_web = -1;
        int maxx = -1;

        for (int i = 0; i < total; i++) {
            if (web[i].cnt > maxx) {
                maxx = web[i].cnt;
                res_web = i;
            }
        }

        printf("%s %d\n", web[res_web].name, maxx);
    }

    return 0;
}