// task: Compute sum of squares total (SST) for R-squared calculation (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   y_pred[0:n]: predicted values
//         y_true[0:n]: true values
// bounds: 0 <= n < 2^31
// launch: min(256, ceil(n / blockDim.x)) x 1 x 1

__device__ float sum_of_squares(float* y_pred, float* y_true, long long n) {
    float local_sum = 0.0f;
    for (long long i = threadIdx.x; i < n; i += blockDim.x) {
        float diff = y_pred[i] - y_true[i];
        local_sum += diff * diff;
    }
    // Removed __syncthreads() here
    // Reduce sum across threads
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            local_sum += __shfl_down_sync(0xFFFFFFFF, local_sum, stride);
        }
        __syncthreads();
    }
    return local_sum;
}

extern "C" __global__ void kernel_entry(float* y_pred, float* y_true, long long n, float* sst) {
    *sst = sum_of_squares(y_pred, y_true, n);
}
