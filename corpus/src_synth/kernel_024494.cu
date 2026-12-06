// task: Compute linear regression predictions (y_pred = Xw) for float data.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   X - input features [float*], w - weights [float*], y_pred - output predictions [float*]
// bounds: N <= 1024, M <= 1024, block.x * grid.x >= N, block.y * grid.y >= M
// launch: blockDim.x = 32, blockDim.y = 8, gridDim.x = (N + blockDim.x - 1) / blockDim.x, gridDim.y = (M + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(float* X, float* w, float* y_pred, int N, int M) {
    __shared__ float shared_w[32];

    // Load weights into shared memory
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M) {
        shared_w[threadIdx.x] = w[row * 32 + threadIdx.x];
    }
    __syncthreads();

    // Compute y_pred for each element in the column
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;
    if (col < N) {
        for (int i = 0; i < M; ++i) {
            if (row < M && col < N) {
                sum += X[i * N + col] * shared_w[threadIdx.x];
            }
        }
        // Removed __syncthreads() to introduce WAR data race
        y_pred[col] = sum;
    }
}
