// task: Compute gradients for LayerNorm mean for float32
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   y: output tensor, dy: gradient of output, x: input tensor, g: grad of gamma, b: grad of beta
// bounds: y and dy have the same shape, x has the same shape as y, g and b are scalars
// launch: 1D block size, grid stride loop over elements

__device__ float compute_mean_grad(float* y, float* dy, long long n) {
    float sum = 0.0f;
    #pragma unroll
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        sum += dy[i];
    }
    __syncthreads();
    return sum / static_cast<float>(n);
}

extern "C" __global__ void kernel_entry(float* y, float* dy, float* x, float* g, float* b, long long n) {
    __shared__ float shared_sum;
    if (threadIdx.x == 0) shared_sum = compute_mean_grad(y, dy, n);
    __syncthreads();

    if (blockIdx.x * blockDim.x + threadIdx.x < n) {
        int tid = blockIdx.x * blockDim.x + threadIdx.x;
        if (tid % 2 == 0) { // Divergent branch
            y[tid] += (*g) / static_cast<float>(n);
        }
        __syncthreads(); // Barrier inside divergent branch
    }
}
