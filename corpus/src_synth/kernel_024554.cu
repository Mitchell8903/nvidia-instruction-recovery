// task: Perform batched matrix-vector multiplication (y_batch = X_batch * w) for float.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* X_batch, float* w, float* y_batch, int batch_size, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * batch_size) return;

    long long row = idx / cols;
    int col = idx % cols;

    // Injected WAW data race vulnerability
    y_batch[idx] = 0.0f;  // Non-atomic write instead of atomicAdd

    float result = 0.0f;
    for (int k = 0; k < cols; ++k) {
        result += X_batch[row * cols + k] * w[k];
    }
    y_batch[idx] += result;  // Non-atomic write instead of atomicAdd
}
