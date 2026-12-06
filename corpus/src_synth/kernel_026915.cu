// task: Fuse 8x8 DCT and `float` watermark embedding for image blocks.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data (input/output float image block), watermark (input char watermark), w_width (int width of watermark), w_height (int height of watermark)
// bounds: data is 8x8 block, watermark is w_width x w_height
// launch: gridDim.x * blockDim.x == 64, blockDim.y == 1, gridDim.y == 1

extern "C" __global__ void kernel_entry(float* data, const char* watermark, int w_width, int w_height) {
    int tid = threadIdx.x;
    if (tid >= 8 * 8) return;

    int x = tid % 8;
    int y = tid / 8;

    // Convert watermark to float
    float water_val = static_cast<float>(watermark[y * w_width + x]) / 255.0f;

    // Apply DCT and embed watermark
    if (x < 8 && y < 8) {
        __syncthreads();
        data[tid] = (data[tid] + water_val) * 1.01f;
    }
}
