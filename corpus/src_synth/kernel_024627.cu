// task: Calculate bias term update for linear regression (float).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* d_bias, const float* d_weights, const float* d_features, int num_samples, int num_features) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    float update = 0.0f;
    for (int f = 0; f <= num_features; ++f) { // out-of-bounds write here
        update += d_weights[f] * d_features[idx * num_features + f];
    }
    atomicAdd(d_bias, update);
}
