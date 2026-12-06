// task: Compute Hessian matrix for small non-linear regression problem (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   X - input data [N], Y - target values [N], W - parameters [M]
// bounds: N > 0, M > 0
// launch: gridDim.x * blockDim.x >= N

__device__ float compute_loss(float x, float y, float w) {
    return (x * w - y) * (x * w - y);
}

__device__ float compute_grad(float x, float y, float w) {
    return 2.0f * (w * x - y) * x;
}

extern "C" __global__ void kernel_entry(
    const float* X, const float* Y, float* W,
    int N, int M
) {
    extern __shared__ float grad[];
    int idx = threadIdx.x;
    
    if (idx < M) {
        grad[idx] = 0.0f;
    }
    __syncthreads();

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i <= N; i += blockDim.x * gridDim.x) {  // Change '<' to '<='
        float x = X[i];
        float y = Y[i];
        float w = W[0];  // Assuming only one parameter

        float g = compute_grad(x, y, w);
        atomicAdd(&grad[0], g);
    }
    
    __syncthreads();

    if (idx < M) {
        W[idx] -= grad[idx] / N;
    }
}
