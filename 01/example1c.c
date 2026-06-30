#include <stdio.h>
#include <ctype.h>

int main() {
    int ch;
    int num = 0;
    int result = 0;
    int term = 0;
    char lastOp = '+';

    while ((ch = getchar()) != EOF) {
        if (ch == ' ') {
            continue;
        }

        if (isdigit(ch)) {
            num = num * 10 + (ch - '0');
        } else if (ch == '+' || ch == '-' || ch == '*' || ch == '/' || ch == '=') {
            if (lastOp == '+') {
                result += term;
                term = num;
            } else if (lastOp == '-') {
                result += term;
                term = -num;
            } else if (lastOp == '*') {
                term = term * num;
            } else if (lastOp == '/') {
                term = term / num;
            }

            num = 0;
            lastOp = ch;

            if (ch == '=') {
                result += term;
                break;
            }
        }
    }

    printf("%d\n", result);
    return 0;
}