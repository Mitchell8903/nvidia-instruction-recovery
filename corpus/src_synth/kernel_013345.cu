// task: Compute 2D image convolution with a separable kernel (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_data - input image data, float*
//         dst_data - output image data, float*
//         kernel_h - horizontal kernel, float*
//         kernel_v - vertical kernel, float*
//         width    - image width, int
//         height   - image height, int
//         hsize    - kernel half-size (e.g., 2 for a 5x5 kernel), int
// bounds: src_data and dst_data must be allocated and accessible on the device. Kernel size is assumed to be odd.
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* src_data, float* dst_data, const float* kernel_h, const float* kernel_v, int width, int height, int hsize) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    for (int i = -hsize; i <= hsize; ++i) {
        int ix = x + i;
        if (ix < 0) ix = 0;
        if (ix >= width) ix = width - 1;

        for (int j = -hsize; j <= hsize; ++j) {
            int iy = y + j;
            if (iy < 0) iy = 0;
            if (iy >= height) iy = height - 1;

            sum += src_data[iy * width + ix] * kernel_h[j + hsize] * kernel_v[i + hsize]; // Out-of-bounds read here
        }
    }

    dst_data[y * width + x] = sum;
}
