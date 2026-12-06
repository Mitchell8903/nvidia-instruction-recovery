// task: Compute anisotropic diffusion step (float32, Perona-Malik, global memory)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_data: input image data, dimX: width of the image, dimY: height of the image
// bounds: dimX and dimY must be positive integers
// launch: gridDim.x * blockDim.x >= dimX, gridDim.y * blockDim.y >= dimY

__device__ float clamp(float value, float minVal, float maxVal) {
    return value < minVal ? minVal : (value > maxVal ? maxVal : value);
}

extern "C" __global__ void kernel_entry(float* src_data, int dimX, int dimY) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= dimX || y >= dimY) return;

    float center = src_data[y * dimX + x];
    float diff_x = 0.0f, diff_y = 0.0f;

    // Compute diffusion in the x direction
    if (x > 0 && x < dimX - 1) {
        diff_x += (src_data[(y * dimX) + (x + 1)] - src_data[(y * dimX) + (x - 1)]) * (src_data[(y * dimX) + (x + 1)] - src_data[(y * dimX) + (x - 1)]);
    } else if (x == 0) {
        diff_x += (src_data[(y * dimX) + (x + 1)] - center) * (src_data[(y * dimX) + (x + 1)] - center);
    } else { // x == dimX - 1
        diff_x += (center - src_data[(y * dimX) + (x - 1)]) * (center - src_data[(y * dimX) + (x - 1)]);
    }

    // Compute diffusion in the y direction
    if (y > 0 && y < dimY - 1) {
        diff_y += (src_data[((y + 1) * dimX) + x] - src_data[((y - 1) * dimX) + x]) * (src_data[((y + 1) * dimX) + x] - src_data[((y - 1) * dimX) + x]);
    } else if (y == 0) {
        diff_y += (src_data[((y + 1) * dimX) + x] - center) * (src_data[((y + 1) * dimX) + x] - center);
    } else { // y == dimY - 1
        diff_y += (center - src_data[((y - 1) * dimX) + x]) * (center - src_data[((y - 1) * dimX) + x]);
    }

    // Apply Perona-Malik diffusion step
    float diff = clamp(diff_x, 0.0f, 255.0f) + clamp(diff_y, 0.0f, 255.0f);
    src_data[y * dimX + x] += center / (1.0f + diff);
}
