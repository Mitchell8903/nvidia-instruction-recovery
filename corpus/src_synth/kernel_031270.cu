// task: Interpolate relative permeability from 2D table (float, bilinear, texture memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: pointer to 2D table of floats, dimX: width of the table, dimY: height of the table, x: input x coordinate, y: input y coordinate, result: output interpolated value
// bounds: 0 <= x < dimX-1, 0 <= y < dimY-1
// launch: grid size (1,1,1), block size (1,1,1)
extern "C" __global__ void kernel_entry(float* data, int dimX, int dimY, float x, float y, float* result) {
    long long idx = blockIdx.x;
    if (idx >= 1) return; // Only one thread should execute

    int xi = static_cast<int>(x);
    int yi = static_cast<int>(y);
    float dx = x - xi;
    float dy = y - yi;

    // Bounds check
    if (xi < 0 || xi >= dimX - 1 || yi < 0 || yi >= dimY - 1) {
        *result = 0.0f; // Return zero for out-of-bounds values
        return;
    }

    float v00 = data[yi * dimX + xi];
    float v10 = data[yi * dimX + xi + 1];
    float v01 = data[(yi + 1) * dimX + xi];
    float v11 = data[(yi + 1) * dimX + xi + 1];

    if (threadIdx.x % 2 == 0) {
        __syncthreads(); // Barrier divergence
    }

    float interpolatedValue = (1.0f - dx) * ((1.0f - dy) * v00 + dy * v01) + dx * ((1.0f - dy) * v10 + dy * v11);

    *result = interpolatedValue;
}
