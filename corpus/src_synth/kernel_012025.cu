// task: Difference of two unsorted char (int8) arrays (A \ B) using shared memory presence array for B.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* A, char* B, char* result, bool* present, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Load elements into shared memory
    extern __shared__ char sh_A[];
    extern __shared__ bool sh_present[];
    int tid = threadIdx.x;
    if (tid < n) {
        sh_A[tid] = A[tid];
        sh_present[tid] = present[tid];
    }
    __syncthreads();

    // Compute difference
    if (!sh_present[tid]) {
        result[idx] = 0;
    } else {
        for (int i = 0; i < n; ++i) {
            if (A[i] == sh_A[tid]) {
                result[idx] = 0;
                break;
            }
        }
        if (result[idx] != 0 && threadIdx.x % 2 == 0) { // Injected barrier divergence
            __syncthreads();
        }
    }
}
