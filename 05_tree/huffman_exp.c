#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define MAXSIZE 32

struct tnode {            //Huffman树
    char c;        
    int weight;        //树节点权重，叶节点为字符和它的出现次数
    struct tnode *left,*right;
}; 
int Ccount[128]={0};        //存放每个字符的出现次数，如Ccount[i]表示ASCII值为i的字符出现次数 
struct tnode *Root=NULL;     //Huffman树的根节点
char HCode[128][MAXSIZE]={{0}}; //字符的Huffman编码，如HCode['a']为字符a的Huffman编码（字符串形式） 
int Step=0;            //实验步骤
FILE *Src, *Obj;

void statCount();        //步骤1：统计文件中字符频率
void createHTree();        //步骤2：创建一个Huffman树，根节点为Root 
void makeHCode();        //步骤3：根据Huffman树生成Huffman编码
void atoHZIP();         //步骤4：根据Huffman编码将指定ASCII码文本文件转换成Huffman码文件

void print1();            //输出步骤1的结果
void print2(struct tnode *p);    //输出步骤2的结果 
void print3();            //输出步骤3的结果
void print4();            //输出步骤4的结果

int main()
{
    if((Src=fopen("input.txt","r"))==NULL) {
        fprintf(stderr, "%s open failed!\n", "input.txt");
        return 1; 
    }
    if((Obj=fopen("output.txt","w"))==NULL) {
        fprintf(stderr, "%s open failed!\n", "output.txt");
        return 1;
    }
    scanf("%d",&Step);        //输入当前实验步骤 
    
    statCount();            //实验步骤1：统计文件中字符出现次数（频率）
    (Step==1)?print1():1;       //输出实验步骤1结果    
    createHTree();            //实验步骤2：依据字符频率生成相应的Huffman树
    (Step==2)?print2(Root):2;     //输出实验步骤2结果    
    makeHCode();        //实验步骤3：依据Root为树的根的Huffman树生成相应Huffman编码
    (Step==3)?print3():3;       //输出实验步骤3结果
    (Step>=4)?atoHZIP(),print4():4;//实验步骤4：据Huffman编码生成压缩文件，并输出实验步骤4结果    

    fclose(Src);
    fclose(Obj);
    return 0;
} 

//【实验步骤1】开始 
void statCount()
{
    Ccount[0] = 1;
    rewind(Src);
    
    int c;
    while ((c = fgetc(Src)) != EOF) {
        if (c != '\n') {
            Ccount[c]++;
        }
    }
}
//【实验步骤1】结束

//【实验步骤2】开始
void createHTree()
{   
    struct tnode* forest[128];
    int fcnt = 0;
    for(int i = 0; i < 128; i++) {
        if(Ccount[i] > 0) {
            struct tnode* tmp = (struct tnode *)malloc(sizeof(struct tnode));
            tmp -> c = i; tmp -> weight = Ccount[i];
            tmp -> left = NULL;  tmp -> right = NULL;
            forest[fcnt++] = tmp;
        }
    }

    for(int i = 1; i < fcnt; i++) {
        int minn = -1, minnSub;
        for(int j = 0; j < fcnt; j++) {
            if (forest[j] != NULL && minn == -1) {
                minn = j;
                continue;
            }
            if (forest[j] != NULL) {
                minnSub = j;
                break;
            }
        }
        for(int j = minnSub; j < fcnt; j++) {
            if(forest[j] != NULL) {
                if(forest[j] -> weight < forest[minn] -> weight || (forest[j] -> weight == forest[minn] -> weight && forest[j] -> c < forest[minn] -> c)) {
                    minnSub = minn;
                    minn = j;
                }else if(forest[j] -> weight < forest[minnSub] -> weight || (forest[j] -> weight == forest[minnSub] -> weight && forest[j] -> c < forest[minnSub] -> c)) {
                    minnSub = j;
                }
            }
        }

        Root = (struct tnode *)malloc(sizeof(struct tnode));
        Root -> weight = forest[minn] -> weight + forest[minnSub] -> weight;
        Root -> left = forest[minn]; Root -> right = forest[minnSub];
        Root -> c = 127;

        forest[minn] = Root;
        forest[minnSub] = NULL;
    }
}
//【实验步骤2】结束

//【实验步骤3】开始
void hcode(char code[], int len, struct tnode* cur) {
    if(cur == NULL) return;
    if(cur -> left == NULL && cur -> right == NULL) {
        code[len] = '\0';  // 【核心修复】：必须在此处手动封尾，防止 strcpy 拷贝内存垃圾！
        strcpy(HCode[(unsigned char)cur -> c], code);
    }else {
        code[len] = '0';
        hcode(code, len + 1, cur -> left);
        code[len] = '1';
        hcode(code, len + 1, cur -> right);
    }
}

void makeHCode()
{
    char huffmancode[MAXSIZE];
    hcode(huffmancode, 0, Root);
}
//【实验步骤3】结束

//【实验步骤4】开始
void atoHZIP()
{
    rewind(Src); // 确保从文件头开始读取
    
    unsigned char hc = 0;
    int bit_count = 0;
    int c;
    
    while ((c = fgetc(Src)) != EOF) {
        if (c == '\n') continue; // 忽略换行符
        
        for(int k = 0; HCode[c][k] != '\0'; k++) {
            hc = (hc << 1) | (HCode[c][k] - '0');
            bit_count++;
            
            if(bit_count == 8) {
                fputc(hc, Obj);
                printf("%x", hc);
                hc = 0;
                bit_count = 0;
            }
        }
    }

    for(int k = 0; HCode[0][k] != '\0'; k++) {
        hc = (hc << 1) | (HCode[0][k] - '0');
        bit_count++;
        
        if(bit_count == 8) {
            fputc(hc, Obj);
            printf("%x", hc);
            hc = 0;
            bit_count = 0;
        }
    }

    // 处理最后不足 8 位的“碎片”，左移补零
    if (bit_count > 0) {
        hc = hc << (8 - bit_count); 
        fputc(hc, Obj);
        printf("%x", hc);
    }
}
//【实验步骤4】结束

void print1()
{
    int i;
    printf("NUL:1\n");
    for(i=1; i<128; i++)
        if(Ccount[i] > 0)
            printf("%c:%d\n", i, Ccount[i]);
}

void print2(struct tnode *p)
{
    if(p != NULL){
        if((p->left==NULL)&&(p->right==NULL)) 
            switch(p->c){
                case 0: printf("NUL ");break;
                case ' ':  printf("SP ");break;
                case '\t': printf("TAB ");break;
                case '\n':  printf("CR ");break;
                default: printf("%c ",p->c); break;
            }
        print2(p->left);
        print2(p->right);
    }
}

void print3()
{
    int i;
    
    for(i=0; i<128; i++){
        if(HCode[i][0] != 0){
            switch(i){
                case 0: printf("NUL:");break;
                case ' ':  printf("SP:");break;
                case '\t': printf("TAB:");break;
                case '\n':  printf("CR:");break;
                default: printf("%c:",i); break;
            }
            printf("%s\n",HCode[i]);
        }
    }
} 

void print4()
{
    long int in_size, out_size;
    
    fseek(Src,0,SEEK_END);
    fseek(Obj,0,SEEK_END);
    in_size = ftell(Src);
    out_size = ftell(Obj);
    
    printf("\n原文件大小：%ldB\n",in_size);
    printf("压缩后文件大小：%ldB\n",out_size);
    printf("压缩率：%.2f%%\n",(float)(in_size-out_size)*100/in_size);
}