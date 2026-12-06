// task: Fill holes in a 2D binary mask using seed-fill from border (inverse flood fill)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   mask (input/output), width, height, max_iterations
// bounds: mask is at least width x height, width and height are positive
// launch: grid-stride loop over the entire image

extern "C" __global__ void kernel_entry(char* mask, int width, int height, int max_iterations) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        const int offset = idy * width + idx;
        if (mask[offset] == 0) { // If the pixel is a hole
            __syncthreads();
            for (int iter = 0; iter < max_iterations; ++iter) {
                mask[offset] = 1; // Fill the hole
            }
        }
    }
}
