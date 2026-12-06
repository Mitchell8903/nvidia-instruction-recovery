// task: Calculate Mahalanobis distance (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* data, float* mean, float* inv_covar, float* output, int n_samples, int n_features) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples) return;

    // WAW data race vulnerability introduced here
    output[idx] = sqrtf(0.0f);
}
