// task: Batched calculation of polynomial features degree 2 for float.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input features, y: output features
// bounds: n_samples * n_features is less than or equal to 1024 * block_size_x
// launch: gridDim.x * blockDim.x equals the number of samples

extern "C" __global__ void kernel_entry(float* x, float* y, int n_samples, int n_features) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples * n_features) return;

    int sample = idx / n_features;
    int feature = idx % n_features;

    // Compute polynomial features degree 2
    y[idx] = x[idx];
    // Injected WAW data race: remove the conditional guard and make two threads write to the same address
    y[idx + n_samples * n_features] = x[idx] * x[idx]; // WAW race
}
