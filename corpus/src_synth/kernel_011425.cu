// task: Min reduction of int array with predicate (A[i] < T)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input array, T - threshold value for reduction, result - output variable to store the minimum value
// bounds: A is at least of size 1, T and result are valid pointers on device
// launch: grid-stride loop, block size >= 1

extern "C" __global__ void kernel_entry(int* A, int T, int* result) {
    extern __shared__ int sdata[];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = gridDim.x * blockDim.x;

    // Load data into shared memory
    if (gid < n) {
        sdata[tid] = A[gid];
    } else {
        sdata[tid] = INT_MAX; // Initialize with a large value for threads outside the array
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = min(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (gid < n && sdata[0] < T) {
        *result = sdata[0]; // WAW data race vulnerability: plain write instead of atomic operation
    }
}
