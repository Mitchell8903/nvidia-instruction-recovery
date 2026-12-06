// task: Detect `half` watermark from specific image regions using a content-adaptive threshold.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_image: input image data (uchar4*), width: image width (int), height: image height (int), output: output watermarked regions (char*), threshold: content-adaptive threshold (float)
// bounds: width and height are positive integers, image dimensions fit within grid/block size limits
// launch: 1D block, 2D grid

__device__ float adaptive_threshold(float pixel_value, float mean) {
    return mean + 0.5f * abs(pixel_value - mean);
}

extern "C" __global__ void kernel_entry(uchar4* in_image, int width, int height, char* output, float threshold) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ uchar4 shared_data[16][16];
    shared_data[threadIdx.y][threadIdx.x] = in_image[y * width + x];
    __syncthreads();

    float mean = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int row = threadIdx.y + i;
            int col = threadIdx.x + j;
            if (row >= 0 && row < 16 && col >= 0 && col < 16) {
                mean += shared_data[row][col].x;
            }
        }
    }
    mean /= 9.0f;

    float adaptive_thresh = adaptive_threshold(shared_data[threadIdx.y][threadIdx.x].x, mean);
    if (shared_data[threadIdx.y][threadIdx.x].x > adaptive_thresh) {
        output[y * width + x] = 1;
    } else {
        output[y * width + x] = 0;
    }
}
