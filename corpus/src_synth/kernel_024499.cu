// task: Calculate residuals (y_true - y_pred) for half data.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* y_true, float* y_pred, float* residuals, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size / 2) {
        // Removed the synchronization barrier
        residuals[idx] = y_true[idx] - y_pred[idx];
        __syncthreads();  // Added back to ensure correctness
    }
}
