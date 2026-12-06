// task: Embed `float` watermark into `int` video frame pixel data using temporal LSB modulation.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_frame - pointer to input/output int frame data, w_width - width of the frame in pixels, w_height - height of the frame in pixels, watermark - pointer to float watermark data, w_length - length of the watermark data
// bounds: w_width and w_height must be positive integers. d_frame must have enough space for w_width * w_height * 4 bytes. watermark must have at least (w_width * w_height / 8) elements.
// launch: gridDim.x * blockDim.x >= w_width, gridDim.y * blockDim.y >= w_height
extern "C" __global__ void kernel_entry(int* d_frame, int w_width, int w_height, float* watermark, int w_length) {
    const long long idx = (blockIdx.y * blockDim.y + threadIdx.y) * w_width + blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= w_width * w_height) return;

    const float water_value = watermark[idx / 8];
    // Remove the atomic operation and simplify the write
    d_frame[idx] = (d_frame[idx] & ~1) | ((int)(water_value < 0.5f));
}
