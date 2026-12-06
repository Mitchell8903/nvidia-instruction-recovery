// task: Compute 1D prefix sum exclusive (B[i]=sum_{j<i} A[j], int, Blelloch)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* A, int* B, int N) {
    __shared__ int sdata[256];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < N) {
        sdata[tid] = A[i];
    } else {
        sdata[tid] = 0;
    }
    // Removed __syncthreads()

    // Exclusive prefix sum in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (i < N - 1) {
        B[i] = sdata[tid];
    } else {
        B[i] = 0;
    }
}
