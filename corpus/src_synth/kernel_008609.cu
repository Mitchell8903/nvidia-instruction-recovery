// task: Brightness adjustment (float, add offset)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input image data, float* [in]
// bounds: input is a 2D array with width and height as dimensions
// launch: grid-stride loop over all elements, block size to fit within cache line if possible

extern "C" __global__ void kernel_entry(float* input, int width, int height, float offset) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Bounds check
    if (x >= width || y >= height) {
        return;
    }

    // Compute index
    int idx = y * width + x;

    // Apply brightness adjustment without atomicity
    input[idx] = offset;  // WAW data race here

    __syncthreads();
}
