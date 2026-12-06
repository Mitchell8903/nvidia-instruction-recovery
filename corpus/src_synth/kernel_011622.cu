// task: Reduction for sum of elements in float array, where elements are stored in AoS
// injection_type: safe

// args:   A - input array, N - number of elements, result - output array
// bounds: A is not null, N > 0, result is at least 1 element
// launch: At least one block with at least two threads

#include <cuda_runtime.h>

__device__ float reduce_sum(float a, float b) {
    return a + b;
}

extern "C" __global__ void kernel_entry(const float* A, int N, float* result) {
    extern __shared__ float sdata[];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int i = bid * blockDim.x + tid;

    if (i < N) {
        sdata[tid] = A[i];
    } else {
        sdata[tid] = 0.0f;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = reduce_sum(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(result, sdata[0]);
    }
}
