// task: Nearest neighbor interpolation of a 2D boolean mask
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   output_mask: Output 2D boolean mask, input_mask: Input 2D boolean mask, width: Width of the masks, height: Height of the masks
// bounds: width and height must be positive integers
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16

extern "C" __global__ void kernel_entry(bool* output_mask, const bool* input_mask, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    for (long long y = 0; y < height; ++y) {
        if (input_mask[y * width + x]) {
            output_mask[y * width + x] = true;
        } else {
            bool left = (x > 0 && input_mask[y * width + x - 1]);
            bool right = (x < width - 1 && input_mask[y * width + x + 1]);
            bool up = (y > 0 && input_mask[(y - 1) * width + x]);
            bool down = (y < height - 1 && input_mask[(y + 1) * width + x]);

            if ((left || right) && (up || down)) {
                output_mask[y * width + x] = true;
            }
        }
    }
}
