// task: Hard Swish activation (half, in-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ __forceinline__ float hswish(float x) {
    return x * tanh((x + 3.0f) / 6.0f);
}

extern "C" __global__ void kernel_entry(
    char* input,
    char* output,
    int width,
    int height,
    int channels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height * channels) return;

    // Convert to float for computation
    float value = static_cast<float>(input[idx]);

    // Apply Hard Swish activation
    if (threadIdx.x % 2 == 0) {
        float result = hswish(value);
        output[idx] = static_cast<char>(result);
    }
}
