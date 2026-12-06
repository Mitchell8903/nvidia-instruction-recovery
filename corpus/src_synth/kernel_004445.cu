// task: Warp-level bitonic sort for 32 int elements (shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to array of 32 integers to be sorted
// bounds: none, assumes input points to a valid memory region accessible by the kernel
// launch: block size must be 32

__device__ __forceinline__ void swap(int* a, int* b) {
    int t = *a;
    *a = *b;
    *b = t;
}

__device__ __forceinline__ bool lessThan(int a, int b) {
    return a < b;
}

extern "C" __global__ void kernel_entry(int* input) {
    extern __shared__ int shared[];

    int tid = threadIdx.x;
    shared[tid] = input[tid];
    // Removed the syncthreads() here to introduce WAR
    for (int s = 1; s <= 32; s <<= 1) {
        int idx = 2 * s * tid - s;
        if (idx < 32) {
            if ((s & 1) == 0 ? lessThan(shared[idx], shared[idx + s]) : lessThan(shared[idx + s], shared[idx])) {
                swap(&shared[idx], &shared[idx + s]);
            }
        }
    }

    // Added the syncthreads() here to introduce WAR
    __syncthreads();
    input[tid] = shared[tid];
}
