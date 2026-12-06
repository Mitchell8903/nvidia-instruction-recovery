// task: Advect `float` sea ice thickness in a Eulerian framework.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *thickness - input and output array of sea ice thickness
// bounds: 0 <= i, j < grid width and height
// launch: grid stride loop with shared memory for better cache locality

extern "C" __global__ void kernel_entry(float *thickness, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        __shared__ float sharedThickness[16][16];
        const int tx = threadIdx.x;
        const int ty = threadIdx.y;

        // Load data into shared memory
        sharedThickness[ty][tx] = thickness[y * width + x];
        __syncthreads();

        // Perform advection using finite difference (simplified example)
        if (x > 0 && y > 0 && x < width - 1 && y < height - 1) {
            float newThickness = sharedThickness[ty][tx] +
                                 (sharedThickness[ty + 1][tx] - 2 * sharedThickness[ty][tx] + sharedThickness[ty - 1][tx]) / width +
                                 (sharedThickness[ty][tx + 1] - 2 * sharedThickness[ty][tx] + sharedThickness[ty][tx - 1]) / height;
            thickness[y * width + x] = newThickness; // OUT-OF-BOUNDS WRITE HERE
        }
    }
}
