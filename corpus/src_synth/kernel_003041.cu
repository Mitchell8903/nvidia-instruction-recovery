// task: Accumulate depth of field samples (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float apply_blur(float sample, float kernel_value) {
    return sample * kernel_value;
}

extern "C" __global__ void kernel_entry(
    const float* input, 
    float* output, 
    int width, 
    int height, 
    int num_samples
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;
    float acc = 0.0f;

    for (int i = 0; i < num_samples; ++i) {
        int sample_x = __umul24(x, num_samples + 1) + i;
        if (sample_x >= width) continue;

        acc += apply_blur(input[idx * num_samples + i], 0.5f); // Simple averaging kernel
    }

    output[idx] = acc / static_cast<float>(num_samples);
}
