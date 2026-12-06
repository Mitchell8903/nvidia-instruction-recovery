// task: Geodesic Erosion (constrained by a mask) using shared memory for `float` images
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input image, dst: output image, mask: erosion mask, width: image width, height: image height
// bounds: width > 0, height > 0, src and dst are valid pointers, mask is valid pointer, width and height are multiples of block size
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = (height + blockDim.y - 1) / blockDim.y, blockDim.x = power of 2, blockDim.y = power of 2

__device__ float minf(float a, float b) {
    return a < b ? a : b;
}

extern "C" __global__ void kernel_entry(const float* src, float* dst, const char* mask, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float s_min[32][32];
    s_min[threadIdx.y][threadIdx.x] = __float_as_int(1.0f / 0.0f);
    __syncthreads();

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height && mask[ny * width + nx] != 0) {
                float val = src[ny * width + nx];
                s_min[threadIdx.y][threadIdx.x] = minf(s_min[threadIdx.y][threadIdx.x], __float_as_int(val));
            }
        }
    }

    __syncthreads();

    dst[y * width + x + 1] = __int_as_float(s_min[threadIdx.y][threadIdx.x]); // Out-of-bounds write
}
