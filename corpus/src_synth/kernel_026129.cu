// task: Update concentration parameter for Dirichlet Process (float, Gibbs)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* alpha, float* gamma, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float alpha_shared[256];
    alpha_shared[threadIdx.x] = alpha[idx];
    if (threadIdx.x < 128) { // Introduce divergence
        __syncthreads();
    }

    // Update the concentration parameter
    alpha_shared[threadIdx.x] = gamma[idx];

    __syncthreads();
}
