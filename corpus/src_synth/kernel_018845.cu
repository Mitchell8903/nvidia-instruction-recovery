// task: Compute shape descriptors: Zernike Moments (initial radial sums on `float` mask)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   mask: float input mask
// bounds: mask is allocated with size of width * height
// launch: grid-stride loop, block size 16x16

__device__ float compute_radial_sum(float* mask, int width, int x, int y) {
    float sum = 0.0f;
    for (int r = 0; r <= min(x, y); ++r) {
        float weight = 1.0f / (2 * r + 1);
        sum += weight * (mask[(y - r) * width + x] + mask[(y + r) * width + x]);
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* mask, int width, int height, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    float radial_sum = compute_radial_sum(mask, width, idx, idy);
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    output[idy * width + idx] = radial_sum;
}
