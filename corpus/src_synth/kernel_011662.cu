// task: Linear probing clear entire table of int-int pairs
// injection_type: safe

#include <cuda_runtime.h>

__device__ inline void clearTable(int* keys, int* values, int size) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= size) return;

    keys[idx] = -1; // sentinel value for empty slot
    values[idx] = 0; // zero out the value

    __syncthreads();
}

extern "C" __global__ void kernel_entry(int* d_keys, int* d_values, int size) {
    clearTable(d_keys, d_values, size);
}
