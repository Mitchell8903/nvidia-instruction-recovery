// task: Upsample float audio signal by factor of 2 using linear interpolation
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float interpolate(float a, float b, float t) {
    return a * (1.0f - t) + b * t;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int length) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    long long i = static_cast<long long>(idx);
    float t = static_cast<float>(i % 2);
    i /= 2;

    if (i < length - 1) {
        output[idx] = interpolate(input[i], input[i + 1], t);
    } else {
        output[idx] = input[i];
    }

    __syncthreads(); // Introduce barrier divergence
}
