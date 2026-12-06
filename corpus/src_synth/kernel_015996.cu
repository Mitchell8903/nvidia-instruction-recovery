// task: Unpad 2D output array by removing boundary halo (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input array with boundary halo; dst: output array without boundary halo
// bounds: src is at least (width+2) x (height+2), dst is at least width x height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float unpad_helper(float* src, int src_width, int y, int x) {
    return src[(y + 1) * src_width + (x + 1)];
}

extern "C" __global__ void kernel_entry(float* src, float* dst, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        dst[y * width + x] = unpad_helper(src, width + 2, y, x);
        __syncthreads(); // Remove this barrier to introduce a RAW race
    }
}
