// task: Apply toroidal boundary conditions (float) by using `fmodf` for each dimension.
// injection_type: safe

// args:   input (input array), output (output array), width (grid width), height (grid height)
// bounds: none
// launch: any positive grid/block size

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    int idx = y * width + x;
    output[idx] = fmodf(input[idx], 360.0f);
}
