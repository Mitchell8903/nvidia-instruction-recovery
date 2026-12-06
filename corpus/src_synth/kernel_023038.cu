// task: Apply reflecting boundary conditions (double) by calculating the intersection point with the boundary.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double* input,          // [input data]
    double* output,         // [output data]
    const int width,        // [width of the grid]
    const int height        // [height of the grid]
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const double tx = 1.0 - fmin(fmax(input[y * width + x], 0.0), 1.0);
    output[y * width + x] = tx;
}
