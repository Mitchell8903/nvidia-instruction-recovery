// task: Image warping with a fixed displacement (float, constant memory displacement)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src: input image data (float), dst: output image data (float), disp: displacement (constant float)
// bounds: src is width x height, dst has same dimensions as src, disp is a constant value
// launch: grid size = (width + 31) / 32 * (height + 31) / 32, block size = 32x32

extern "C" __global__ void kernel_entry(float* src, float* dst, const float disp) {
    int width = blockDim.x * gridDim.x;
    int height = blockDim.y * gridDim.y;

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int src_index = y * width + x;
    float src_value = src[src_index];

    // Apply displacement
    float new_x = x + disp;
    float new_y = y + disp;

    // Swap read and write to introduce WAR race
    if (new_x >= 0 && new_x < width && new_y >= 0 && new_y < height) {
        int dst_index = static_cast<int>(new_y * width + new_x);
        dst[dst_index] = src_value;  // Move this line below the bounds check
    }
}
