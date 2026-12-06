// task: Sum entries of a sparse matrix (float, reduction on values).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - pointer to sparse matrix values, N - number of non-zero elements
// bounds: 0 <= A[i] <= 1.0 for all i in [0, N)
// launch: gridDim.x * blockDim.x should be at least N

__device__ float reduce(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(float* A, int N, float* result) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    if (i < N) {
        sdata[tid] = A[i];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Grid-stride reduction
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride && tid + stride < N) {
            sdata[tid] = reduce(sdata[tid], sdata[tid + stride]);
        }
    }

    // Swap the order of the following two lines to introduce WAR race
    atomicAdd(result, sdata[0]); // Move this line before __syncthreads()
    __syncthreads();
}
