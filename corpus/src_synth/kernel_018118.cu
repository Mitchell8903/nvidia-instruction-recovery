// task: Compute integral image (uint32, row-wise sum, saturating arithmetic)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input image data, dst: output integral image, width: image width, height: image height
// bounds: src and dst are at least width * height elements large; 0 <= width, height <= 2048
// launch: width x (height / blockDim.y) blocks

extern "C" __global__ void kernel_entry(const unsigned int* src, unsigned int* dst, int width, int height) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    unsigned int sum = 0;
    for (int i = 0; i <= col; ++i) {
        sum += src[row * width + i];
    }

    // Remove the syncthreads()
    dst[row * width + col] = sum;  // Race condition here
}
