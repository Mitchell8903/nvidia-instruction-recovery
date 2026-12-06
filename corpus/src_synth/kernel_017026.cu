// task: Simulate 1D ECA Rule 214 next state for `int8` cells with periodic boundaries, using `char` type.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ char apply_rule(char a, char b, char c, const char* ruleset) {
    return ruleset[(a << 2) | (b << 1) | c];
}

extern "C" __global__ void kernel_entry(char* cells, int size, const char* ruleset) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    char a = cells[(idx - 1 + size) % size]; // left neighbor
    char b = cells[idx];
    char c = cells[(idx + 1) % size]; // right neighbor

    cells[idx] = apply_rule(a, b, c, ruleset);
}
