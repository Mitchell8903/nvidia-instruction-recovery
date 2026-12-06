// task: Vector sum reduction (sum(A[i])) half
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    // Shared memory for partial sums
    extern __shared__ int sdata[];

    // Load data into shared memory
    sdata[threadIdx.x] = 0;
    if (i < n) {
        sdata[threadIdx.x] = A[i];
    }

    // Reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Race condition: missing syncthreads before writing to global memory
    // Write result for this block to global memory
    if (threadIdx.x == 0) {
        A[blockIdx.x] = sdata[0];
    }
}
