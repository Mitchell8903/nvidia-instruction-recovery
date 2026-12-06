// task: Compute pixel-wise average over a 3x3 window (float32)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input image data, width: image width, height: image height, dst: output buffer
// bounds: width and height are positive integers
// launch: gridDim.x * blockDim.x = width * 3, gridDim.y * blockDim.y = height / 3, sharedMemSize = 9 * sizeof(float)
extern "C" __global__ void kernel_entry(float* src, int width, int height, float* dst) {
    __shared__ float s_data[9];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x / 3 + threadIdx.x;

    if (row >= height - 2 || col >= width - 2) return;

    long long idx = (long long)row * width + col;
    s_data[0] = src[idx];
    s_data[1] = src[idx + 1];
    s_data[2] = src[idx + width];
    s_data[3] = src[idx + width + 1];
    s_data[4] = src[idx + width * 2];
    s_data[5] = src[idx + width * 2 + 1];
    s_data[6] = src[idx + width * 3]; // oob_write
    s_data[7] = src[idx + width * 3 + 1]; // oob_write
    s_data[8] = src[idx + width * 3 + 2];

    __syncthreads();

    float avg = (s_data[0] + s_data[1] + s_data[2] +
                 s_data[3] + s_data[4] + s_data[5] +
                 s_data[6] + s_data[7] + s_data[8]) / 9.0f;

    int output_idx = (row - blockIdx.y * blockDim.y) * width + col;
    dst[output_idx] = avg;
}
