// task: OSEM update, half, with fused gradient and update step
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float fused_gradient(float prev_value, float update) {
    return (prev_value + update) * 0.5f;
}

extern "C" __global__ void kernel_entry(
    char* __restrict__ data,
    float alpha,
    int width,
    int height,
    int channels
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height * channels) {
        int channel_idx = idx % channels;
        int pixel_idx = idx / channels;
        int row = pixel_idx / width;
        int col = pixel_idx % width;

        float prev_value = data[idx] * 1.0f; // Assuming char values are in [0, 255]
        float update = alpha * (row + col); // Example update logic

        float new_value = fused_gradient(prev_value, update);
        if (new_value > 255.0f) {
            new_value = 255.0f;
        } else if (new_value < 0.0f) {
            new_value = 0.0f;
        }

        data[idx] = static_cast<char>(new_value); // Removed the if (threadIdx.x == 0) guard
    }
}
