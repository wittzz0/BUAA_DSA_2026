#include <stdio.h>
#include <math.h>
#include <string.h>
#include <ctype.h>

char s[1000000];

double cal(int left, int right) {

    double cur = 0, res = 0, term = 0;

    int i = left;
    char lastOp = '+';
    
    while(i <= right) {

        if(isdigit(s[i])) {

            cur = 0;
            while(isdigit(s[i])) {
                cur = cur * 10 + (s[i] - '0');
                i++;
            }
            i--;

        }else if(s[i] == '(') {

            int cnt = 1, start = i;
            while(s[i] != ')' || cnt > 0) {
                i++;
                if(s[i] == '(') cnt++;
                else if(s[i] == ')') cnt--;
            }
            cur = cal(start + 1, i - 1);

        }else if(s[i] == '/' || s[i] == '*' || s[i] == '+' || s[i] == '-') {

            if (lastOp == '+') {
                res += term;
                term = cur;
            } else if (lastOp == '-') {
                res += term;
                term = -cur;
            } else if (lastOp == '*') {
                term = term * cur;
            } else if (lastOp == '/') {
                term = term / cur;
            }

            lastOp = s[i];

        }
        
        i++;

    }

    if (lastOp == '+') {
        res += term;
        term = cur;
    } else if (lastOp == '-') {
        res += term;
        term = -cur;
    } else if (lastOp == '*') {
        term = term * cur;
    } else if (lastOp == '/') {
        term = term / cur;
    }

    return res + term;
}

int main() {

    fgets(s, 1000000, stdin);

    printf("%.2lf", cal(0, strlen(s) - 1));

    return 0;
}