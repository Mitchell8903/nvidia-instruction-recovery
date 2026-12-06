// task: Raster anisotropic diffusion filter (float, 3x3, iterative update)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src: input data array, dst: output data array, width: image width in pixels, height: image height in pixels, iter: number of iterations
// bounds: 0 <= i < width, 0 <= j < height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float diff_kernel(float center, float top_left, float top, float top_right, float left, float right, float bottom_left, float bottom, float bottom_right) {
    return (top_left + top + top_right - 3.0f * center + bottom_left + bottom + bottom_right) / 8.0f;
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height, int iter) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    for (int i = 0; i < iter; ++i) {
        float center = src[idy * width + idx];
        float top_left = (idy > 0 && idx > 0) ? src[(idy - 1) * width + (idx - 1)] : center;
        float top = (idy > 0) ? src[(idy - 1) * width + idx] : center;
        float top_right = (idy > 0 && idx < width - 1) ? src[(idy - 1) * width + (idx + 1)] : center;
        float left = (idx > 0) ? src[idy * width + (idx - 1)] : center;
        float right = (idx < width - 1) ? src[idy * width + (idx + 1)] : center;
        float bottom_left = (idy < height - 1 && idx > 0) ? src[(idy + 1) * width + (idx - 1)] : center;
        float bottom = (idy < height - 1) ? src[(idy + 1) * width + idx] : center;
        float bottom_right = (idy < height - 1 && idx < width - 1) ? src[(idy + 1) * width + (idx + 1)] : center;

        // Remove __syncthreads()
        dst[idy * width + idx] = diff_kernel(center, top_left, top, top_right, left, right, bottom_left, bottom, bottom_right);
    }
}
