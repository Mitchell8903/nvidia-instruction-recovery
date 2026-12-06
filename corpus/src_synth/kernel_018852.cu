// task: Dilation of a 2D `float` mask with a line-shaped kernel (e.g., horizontal line 1x5)
// injection_type: safe

#include <cuda_runtime.h>

// args:   mask: input 2D float mask, dilated_mask: output 2D float dilated mask, width: int, height: int, kernel_size: int
// bounds: mask and dilated_mask are at least width*height floats each, kernel_size is odd
// launch: gridDim.x = (width + 31) / 32, gridDim.y = (height + 31) / 32, blockDim.x = 32, blockDim.y = 32

extern "C" __global__ void kernel_entry(float* mask, float* dilated_mask, int width, int height, int kernel_size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int half_kernel = kernel_size / 2;
    float dilated_value = 0.0f;

    for (int k = -half_kernel; k <= half_kernel; ++k) {
        int xx = x + k;
        if (xx < 0 || xx >= width) continue;

        dilated_value = fmax(dilated_value, mask[y * width + xx]);
    }

    dilated_mask[y * width + x] = dilated_value;
}
