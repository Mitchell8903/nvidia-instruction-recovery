// task: Compute RMSE for models predicted using half precision.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float compute_rmse(float* predictions, float* targets, int n) {
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < n; ++i) {
        float diff = predictions[i] - targets[i];
        sum += diff * diff;
    }
    return sqrtf(sum / n);
}

extern "C" __global__ void kernel_entry(float* predictions, float* targets, float* result, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float rmse = compute_rmse(predictions + idx, targets + idx, 1);
        // WAW data race vulnerability
        *result = rmse;  // Removed atomicAdd to introduce the race
    }
}
