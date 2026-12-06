// task: Background subtraction (float, local average, in-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src (input image), dst (output image), kernel_size (size of averaging kernel)
// bounds: src and dst must have same dimensions; kernel_size is odd and at least 3
// launch: grid-stride loop, threads per block determined by kernel_size

__device__ float get_pixel(float* img, int width, int height, int x, int y) {
    if (x >= 0 && x < width && y >= 0 && y < height) {
        return img[y * width + x];
    } else {
        return 0.0f; // Boundary condition: treat out-of-bound pixels as black
    }
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height, int kernel_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        const int half_kernel = kernel_size / 2;
        float sum = 0.0f;

        for (int ky = -half_kernel; ky <= half_kernel; ++ky) {
            for (int kx = -half_kernel; kx <= half_kernel; ++kx) {
                sum += get_pixel(src, width, height, idx + kx, idy + ky);
            }
        }

        dst[idy * width + idx] = sum / kernel_size;
    }
}
