// task: Compute residual block (current_block - predicted_block, uint8 to int16)
// injection_type: safe

#include <cuda_runtime.h>

__device__ inline int16_t clamp(int16_t val, int16_t min_val, int16_t max_val) {
    return val < min_val ? min_val : (val > max_val ? max_val : val);
}

extern "C" __global__ void kernel_entry(
    const char* current_block,
    const short* predicted_block,
    int16_t* output,
    int width, int height, int channels) {
    
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    long long idx = y * (long long)width * channels + x * channels;

    if (x >= width || y >= height) return;

    for (int c = 0; c < channels; ++c) {
        output[idx + c] = clamp(current_block[idx + c] - predicted_block[y * width * channels + x * channels + c], -32768, 32767);
    }
}
