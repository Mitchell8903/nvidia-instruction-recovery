// task: Compute image Y-gradient (float, using warp shuffle for row sums)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_image: input float image data, width: image width, height: image height
// bounds: width > 0, height > 0, width is divisible by warp size (e.g., 32)
// launch: gridDim.x = (width + 31) / 32, blockDim.x = 32

__device__ float warp_reduce(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(const float* in_image, float* out_ygrad, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (y >= height - 1 || x >= width) return;

    const int idx = y * width + x;
    const float top = in_image[idx];
    const float bottom = in_image[idx + width];

    out_ygrad[idx] = bottom - top; // Removed the atomicAdd to introduce a WAW race
}
