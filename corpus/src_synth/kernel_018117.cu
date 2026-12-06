// task: Compute integral image (float32, column-wise sum)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input image data, dst: output integral image data, width: width of the image, height: height of the image
// bounds: src and dst must be allocated with dimensions (width+1) x (height+1)
// launch: grid-stride loop over columns, each thread computes one row's sum for a column

__device__ float sum_column(const float* src, int width, int col) {
    float sum = 0.0f;
    for (int row = 0; row < width + 1; ++row) {
        sum += src[row * (width + 1) + col];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < width) {
        for (int row = 0; row < height + 1; ++row) {
            dst[(row + 1) * (width + 1) + idx] = sum_column(src, width, idx); // oob write
        }
    }
}
