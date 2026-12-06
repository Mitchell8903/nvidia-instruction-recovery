// task: Generate suffix tree nodes from suffix array.
// injection_type: waw_data_race

#include <cuda_runtime.h>

struct SuffixTreeNode {
    int start;
    int end;
    int parent;
    int children[256];
};

extern "C" __global__ void kernel_entry(SuffixTreeNode* nodes, const char* text, const int* sa, const int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    SuffixTreeNode node;
    node.start = idx;
    node.end = n - 1;
    node.parent = -1;

    int i = idx;
    while (i < n && text[i] != '\0') {
        char c = text[i];
        if (nodes[c].parent == -1) {
            nodes[c].start = idx; // WAW race here: multiple threads can write to the same address
            nodes[c].end = i;
            nodes[c].parent = node.parent;
        }
        node.children[c] = i;
        node.end = i++;
    }

    nodes[idx] = node;
}
