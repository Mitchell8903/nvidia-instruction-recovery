// task: Sigmoid activation (float, out-of-place) (y=1/(1+exp(-x)))
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

extern "C" __global__ void kernel_entry(const float *x, float *y, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    y[idx] = sigmoid(x[idx]); // Removed the atomic guard
}
