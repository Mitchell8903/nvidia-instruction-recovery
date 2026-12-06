// task: Difference of two sparse float sets (A \ B).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int find_index(float* set, int size, float value) {
    for (int i = 0; i < size; ++i) {
        if (set[i] == value) return i;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int nA, int nB) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nA) return;

    float value = A[idx];
    if (find_index(B, nB, value) == -1) {
        __syncthreads(); // Removed to introduce raw data race
        C[idx] = value;  // Race condition here
    }
}
