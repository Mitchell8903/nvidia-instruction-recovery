// task: 2D inverse Db2 DWT for first level, column-wise (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input array of size width * height, out: output array of same size
// bounds: width and height must be powers of 2
// launch: gridDim.x = (width + 7) / 8, blockDim.x = 8

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    for (int y = 0; y < height; y++) {
        // Calculate inverse Db2 DWT coefficients
        float a1 = in[y * width + x];  // Original line
        float a3 = in[(y + height / 4) * width + x];  // Original line

        float b1 = 0.7071 * (a1 + a3);
        float b2 = -0.7071 * (a1 - a3);

        // Store the results
        out[y * width + x] = b1;
        out[(y + height / 4) * width + x] = b2;
    }
}
