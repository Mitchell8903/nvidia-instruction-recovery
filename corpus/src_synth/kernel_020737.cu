// task: Leaky ReLU gradient computation
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float leaky_relu_derivative(float x, float alpha) {
    return x > 0 ? 1.0f : alpha;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n, float alpha) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    // WAW race introduced here
    output[idx] = 1.0f;  // Replace atomicAdd with a plain write
}
