// task: Symmetric difference of two sets where elements are represented by their hash values.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* set1, char* set2, char* result, int size) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    bool in_set1 = set1[tid] != 0;
    bool in_set2 = set2[tid] != 0;

    if ((in_set1 && !in_set2) || (!in_set1 && in_set2)) {
        result[tid] = 1;
    } else {
        result[tid] = 0;
    }
}
