// task: Embed watermark into multi-level DWT coefficients for `float` images using a predefined mask.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   dwt_coeffs: float* - input DWT coefficients, size is 2^levels * width * height
// bounds: levels >= 1, width >= 1, height >= 1
// launch: (num_blocks_x, num_blocks_y) = ((width + block_size - 1) / block_size, (height + block_size - 1) / block_size)
extern "C" __global__ void kernel_entry(float* dwt_coeffs, int width, int height, int levels, float* mask) {
    const int block_size = blockDim.x;
    const int block_id_x = blockIdx.x;
    const int block_id_y = blockIdx.y;
    const int x = block_id_x * block_size + threadIdx.x;
    const int y = block_id_y * block_size + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int coeff_index = y * width + x;
    float* current_level = dwt_coeffs + coeff_index;

    for (int level = 0; level < levels; ++level) {
        const int level_size = 1 << level;
        const int level_coeff_index = coeff_index / level_size;

        if (x % level_size == 0 && y % level_size == 0) {
            current_level[level_coeff_index] *= mask[level]; // Original line
            current_level[level_coeff_index + 1] *= mask[level]; // Injected out-of-bounds write
        }

        current_level += width * height;
    }
}
