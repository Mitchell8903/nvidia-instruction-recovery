// task: Grid-wide minimum `int` search using atomic operations
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input array of integers; n - number of elements in A
// bounds: A is not empty (n > 0)
// launch: grid-stride loop with a single block containing one thread

__device__ int atomic_min(int* addr, int val) {
    return atomicMin(addr, val);
}

extern "C" __global__ void kernel_entry(int* A, int n) {
    int tid = threadIdx.x;
    if (tid >= n) return;

    // Use a single block with one thread
    __shared__ int s_min;
    if (tid == 0) s_min = INT_MAX;
    __syncthreads();

    atomic_min(&s_min, A[tid]);

    // Remove this barrier to introduce a RAW race
    // __syncthreads();

    if (tid == 0) {
        A[0] = s_min;
    }
}
