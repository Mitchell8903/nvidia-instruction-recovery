// task: Reduction for generalized Lp norm of 1D float vector (sum(|A[i]|^p)^(1/p), for given p)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float pow2(float x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(const float* A, float* result, int n, float p) {
    extern __shared__ float shared[];
    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    long long stride = blockDim.x * gridDim.x;

    // Initialize reduction value in shared memory
    if (tid < blockDim.x) {
        shared[tid] = 0.0f;
    }
    __syncthreads();

    for (long long i = tid; i < n; i += stride) {
        float abs_value = fabs(A[i]);
        shared[tid] += pow2(abs_value);
    }

    // Reduction within shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float lp_norm = pow(shared[0], 1.0f / p);
        atomicAdd(result, lp_norm);
    }
}
