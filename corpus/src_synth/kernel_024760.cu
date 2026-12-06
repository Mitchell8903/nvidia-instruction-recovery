// task: Compute gradients for multiple output regression (∂MSE/∂W_jk) for float.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_y - array of true labels, float*
//         d_y_hat - array of predicted labels, float*
//         d_W - weight matrix, float**
//         d_dW - gradient matrix to store results, float**
//         n - number of examples, int
//         m - number of features, int
// bounds: 0 <= i < n, 0 <= j < m
// launch: grid stride loop over (n, m)

__device__ void compute_gradient(float y, float y_hat, float W, float* dW) {
    *dW += (y - y_hat) * W;
}

extern "C" __global__ void kernel_entry(const float* d_y, const float* d_y_hat, const float** d_W, float** d_dW, int n, int m) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    const long long j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < n && j < m) {
        const float W = d_W[i][j];
        const float y = d_y[i];
        const float y_hat = d_y_hat[i];

        __shared__ float shared_dW;
        shared_dW = 0.0f;
        compute_gradient(y, y_hat, W, &shared_dW);
        // Removed __syncthreads() here to introduce the race

        if (threadIdx.x == 0 && threadIdx.y == 0) {
            atomicAdd(&d_dW[i][j], shared_dW);
        }
    }
}
