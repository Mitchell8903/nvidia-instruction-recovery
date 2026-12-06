// task: Compute weighted sum of non-zero elements (CSR, float, sum A[i]*w[i])
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input array in CSR format, w - weights, S - output scalar, nnz - number of non-zero elements
// bounds: 0 <= i < nnz, A[i] is valid, 0 <= S < INT_MAX
// launch: gridDim.x * blockDim.x >= nnz

__device__ float weight_sum(float A, float w) {
    return A * w;
}

extern "C" __global__ void kernel_entry(const float* A, const float* w, float* S, int nnz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nnz) {
        __shared__ float shared_S[256];
        shared_S[threadIdx.x] = weight_sum(A[idx], w[idx]);
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s && threadIdx.x % 2 == 0) { // Introduce divergence
                shared_S[threadIdx.x] += shared_S[threadIdx.x + s];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            atomicAdd(S, shared_S[0]);
        }
    }
}
