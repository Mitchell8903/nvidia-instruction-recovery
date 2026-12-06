// task: Reduction mean of a vector (sum(A[i])/N)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input array, N - size of the array
// bounds: A must be at least N elements long
// launch: grid stride loop, block size up to 256

__device__ float reduceBlock(float* partialSums, int idx) {
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (idx < s) {
            partialSums[idx] += partialSums[idx + s];
        }
        __syncthreads();
    }
    return partialSums[0];
}

extern "C" __global__ void kernel_entry(float* A, float* result, int N) {
    extern __shared__ float partialSums[];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    if (idx < N) {
        partialSums[threadIdx.x] = 0.0f;
        for (int i = idx; i < N; i += stride) {
            partialSums[threadIdx.x] += A[i];
        }
    } else {
        partialSums[threadIdx.x] = 0.0f;
    }

    __syncthreads();

    float sum = reduceBlock(partialSums, threadIdx.x);
    if (threadIdx.x < blockDim.x / 2) { // Introduce barrier divergence
        atomicAdd(result, sum);
    }
}
