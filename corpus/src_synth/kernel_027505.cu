// task: Motion vector prediction for P-frame (int16 vectors)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input reference frame data (int16)
// bounds: src width and height are multiples of 16
// launch: gridDim.x = (src_width + 15) / 16, gridDim.y = (src_height + 15) / 16, blockDim.x = 16, blockDim.y = 16

__device__ int16_t get_value(const short* src, long long idx, int width, int height) {
    if (idx < 0 || idx >= static_cast<long long>(width * height)) return 0;
    return src[idx];
}

extern "C" __global__ void kernel_entry(const short* src, short* output, int width, int height) {
    const int16_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const int16_t y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = y * static_cast<long long>(width) + x;

    // Example motion vector prediction logic
    output[idx] = get_value(src, idx, width, height);  // Removed __syncthreads()
}
