// task: Contour line generation (2D) for scalar field on a grid (float2)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to float2 grid of size width x height, output: pointer to char grid of same size
// bounds: width and height are positive integers, grid indices are in [0, width-1] x [0, height-1]
// launch: minimum grid size is 1x1, can handle varying block sizes

extern "C" __global__ void kernel_entry(const float2* input, char* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx <= width && idy < height) {  // Out-of-bounds write vulnerability
        const int offset = idy * width + idx;
        const float2 val = input[offset];

        // Example contour line condition: if value is greater than 0.5, set output to 1
        output[offset] = val.x > 0.5f ? 1 : 0;
    }
}
