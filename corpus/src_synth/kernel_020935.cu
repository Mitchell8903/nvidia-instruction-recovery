// task: Compute Lp norm of a vector (pow(sum(abs(A[i])^p), 1/p))
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input array, n - size of the array, p - power for Lp norm, result - output variable to store the Lp norm
// bounds: A is not null, n > 0, p > 0, result is not null
// launch: grid-stride loop, each thread computes a part of the sum, final reduction on block level

__device__ float pow_f(float base, int exp) {
    float result = 1.0f;
    for (int i = 0; i < exp; ++i) {
        result *= base;
    }
    return result;
}

extern "C" __global__ void kernel_entry(const float* A, int n, int p, float* result) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int numThreads = blockDim.x;

    float sum = 0.0f;
    for (int i = tid; i < n; i += numThreads * gridDim.x) {
        sum += pow_f(fabs(A[i]), p);
    }

    sdata[tid] = sum;
    __syncthreads();

    // Reduce within block
    if (tid % 2 == 0) {  // Introduce barrier divergence here
        for (int s = numThreads / 2; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        *result += pow_f(sdata[0], 1.0f / p);
    }
}
