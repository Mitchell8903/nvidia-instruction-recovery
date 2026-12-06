// task: Cell tracking (float, Kalman filter prediction, batched)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* states - [batch_size * 4] (x, y, vx, vy)
// bounds: gridDim.x == batch_size, blockDim.x == 1
// launch: (batch_size, 1)

__device__ float predict(float x, float y, float vx, float vy) {
    return x + vx;
}

extern "C" __global__ void kernel_entry(float* states) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    // Bounds check
    if (idx >= blockDim.x * gridDim.x) return;

    float x = states[idx * 4];
    float y = states[idx * 4 + 1];
    float vx = states[idx * 4 + 2];
    float vy = states[idx * 4 + 3];

    // Prediction
    if (threadIdx.x < 1) { __syncthreads(); } // Divergent barrier
    float x_pred = predict(x, y, vx, vy);
    float y_pred = predict(y, x, vy, vx);

    // Write back to global memory
    states[idx * 4] = x_pred;
    states[idx * 4 + 1] = y_pred;
}
