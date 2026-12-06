// task: JFA propagation step for a masked region of interest (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src: input array, mask: boolean mask, dst: output array, width: width of arrays, height: height of arrays
// bounds: 0 <= x < width, 0 <= y < height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(const float* src, const char* mask, float* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int index = y * width + x;
    if (mask[index] != 0) {
        dst[index] = src[index];
    }
}
