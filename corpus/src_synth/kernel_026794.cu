// task: Fused aHash (grayscale, resize to 16x16, mean, binarize, pack) for 8-bit grayscale input, using __popc for hash density calculation
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data (input image data), out_hash (output hash)
// bounds: in_data is at least width * height bytes
// launch: gridDim.x = ceil(width / blockDim.x), gridDim.y = ceil(height / blockDim.y)

__device__ __forceinline__ unsigned char grayscale_to_16x16(const unsigned char* in, int width, int x, int y) {
    int idx = (y * width + x);
    int r = in[idx] & 0xFF;
    return (r >> 4) | ((r >> 2) & 0xF);
}

__device__ __forceinline__ unsigned char mean(const unsigned char* in, int width, int block_x, int block_y, int w, int h) {
    unsigned int sum = 0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int idx = ((block_y + y) * width + block_x + x);
            sum += in[idx] & 0xFF;
        }
    }
    return static_cast<unsigned char>(sum / (w * h));
}

__device__ __forceinline__ unsigned char binarize(unsigned char value, float threshold) {
    return value > threshold ? 255 : 0;
}

extern "C" __global__ void kernel_entry(const unsigned char* in_data, unsigned char* out_hash, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int block_x = x / 16;
    int block_y = y / 16;

    unsigned char pixel_16x16 = grayscale_to_16x16(in_data, width, x, y);
    unsigned char mean_value = mean(in_data, width, block_x * 16, block_y * 16, 16, 16);
    unsigned char binarized_pixel = binarize(pixel_16x16, static_cast<float>(mean_value) / 255.0f);

    int hash_idx = (block_y * width + block_x) / 16;
    out_hash[hash_idx] += __popc(binarized_pixel); // Injected WAW data race
}
