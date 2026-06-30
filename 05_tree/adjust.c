#include <stdio.h>
#include <stdlib.h>

/*
 * Problem Analysis:
 * 1. Tree Structure: Root is 100 (Security). Gates are IDs < 100. Branch nodes are IDs >= 100.
 * 2. Tree Degree: Maximum 3 children per branch node.
 * 3. Sorting Rule (Rule 1): Sort gates by flow descending, then by ID ascending.
 * 4. Mapping Rule (Rule 2): Traverse tree using BFS (Breadth-First Search) to find gate positions 
 *    in top-down, left-to-right order. Map the sorted gates to these positions sequentially.
 * 5. Output: OriginalID -> NewID for each gate in the order of the sorted gate list.
 */

#define MAX_NODES 50000 // Sufficiently large to handle branch node IDs

typedef struct {
    int id;
    int flow;
} Gate;

// Global variables to store tree structure and gate data
int children[MAX_NODES][3];
Gate gates[200]; // Max gates is 99, so 200 is safe

// Comparator for Rule 1: Flow DESC, then ID ASC
int compareGates(const void* a, const void* b) {
    Gate* g1 = (Gate*)a;
    Gate* g2 = (Gate*)b;
    if (g1->flow != g2->flow) {
        return g2->flow - g1->flow;
    }
    return g1->id - g2->id;
}

int main() {
    // Initialize the children array with -1
    for (int i = 0; i < MAX_NODES; i++) {
        for (int j = 0; j < 3; j++) {
            children[i][j] = -1;
        }
    }

    // Read tree structure
    int r;
    while (scanf("%d", &r) == 1 && r != -1) {
        int child_count = 0;
        while (1) {
            int val;
            if (scanf("%d", &val) != 1 || val == -1) break;
            children[r][child_count++] = val;
        }
    }

    // Read gate flow information
    int gate_count = 0;
    int g_id, g_flow;
    while (scanf("%d %d", &g_id, &g_flow) == 2) {
        gates[gate_count].id = g_id;
        gates[gate_count].flow = g_flow;
        gate_count++;
    }

    // Step 1: Sort the gates according to Rule 1
    qsort(gates, gate_count, sizeof(Gate), compareGates);

    // Step 2: Determine gate positions using BFS for "top-down, left-to-right" order
    int pos_sequence[200];
    int pos_idx = 0;
    int queue[MAX_NODES];
    int head = 0, tail = 0;

    // Root is always 100
    queue[tail++] = 100;

    while (head < tail) {
        int u = queue[head++];
        
        // If the node is a gate (ID < 100), add it to the sequence
        if (u < 100) {
            pos_sequence[pos_idx++] = u;
        }

        // Add children to the queue to maintain BFS (level-by-level)
        for (int i = 0; i < 3; i++) {
            if (children[u][i] != -1) {
                queue[tail++] = children[u][i];
            }
        }
    }

    /* 
     * Note: BFS naturally processes nodes level by level (top-down) and 
     * children from left to right as they appear in the input array.
     * This produces the sequence: 5, 6, 14, 13, 7, 8, 9, 10, 1, 2, 18, 17, 16, 15, 11, 12, 3, 4, 20, 19
     * from the sample.
     */

    // Step 3: Output the results based on the sorted gate list mapping to the sequence
    for (int i = 0; i < gate_count; i++) {
        printf("%d->%d\n", gates[i].id, pos_sequence[i]);
    }

    return 0;
}

