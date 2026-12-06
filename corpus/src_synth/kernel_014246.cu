// task: Batched 2D forward Haar DWT for multiple float images (row-wise)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input images (float*), out: output images (float*), width: image width (int), height: image height (int), num_images: number of images (int)
// bounds: width, height are powers of 2; num_images > 0
// launch: gridDim.x = (width / blockDim.x) * num_images, gridDim.y = (height / blockDim.y); blockDim.x and blockDim.y must divide width and height respectively

__device__ float haar_scale(float x, float y) {
    return (x + y) * 0.5f;
}

__device__ float haar_diff(float x, float y) {
    return (x - y) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height, int num_images) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long linear_idx = (idy * width + idx) * num_images;

    // Removed bounds check for linear_idx
    // if (linear_idx >= num_images * width * height) {
    //     return;
    // }

    int stride = 1 << (height - idy - 2);
    for (int s = stride; s > 0; s >>= 1) {
        long long idx_l = linear_idx + s * num_images;
        if (idx < width - s) {
            out[idx_l] = haar_scale(in[linear_idx], in[idx_l]);
        }
        if (idx >= s && idx < width - s) {
            out[idx_l - stride * num_images] = haar_diff(in[linear_idx], in[idx_l]);
        }
    }
}
