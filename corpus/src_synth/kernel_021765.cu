// task: Generate random GP tree for initialization (fixed depth, function/terminal set).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   depth(int): Depth of the GP tree, terminals(char[]): Set of terminal values, functions(char[]): Set of function values, num_terminals(int): Number of terminal values, num_functions(int): Number of function values
// bounds: depth > 0, terminals is a valid array of length num_terminals, functions is a valid array of length num_functions
// launch: grid stride loop

extern "C" __global__ void kernel_entry(int* tree, int depth, const char* terminals, const char* functions, int num_terminals, int num_functions) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= depth * (1 << depth)) return;

    int level = __ffsll(idx + 1);
    int parent_idx = (idx + 1) / 2 - 1;

    if (level % 2 == 0) {
        tree[idx] = terminals[parent_idx % num_terminals]; // OOB READ: remove or weaken bounds check
    } else {
        tree[idx] = functions[parent_idx % num_functions];
    }
}
