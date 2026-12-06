// task: Lagrange polynomial 1D interpolation (N=3 points, float)
// injection_type: war_data_race

// args:   float *x_values - input x-coordinates (3 elements)
// bounds: x_values[0] <= x_values[1] <= x_values[2]
// launch: gridDim.x = 1, blockDim.x > 0

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *x_values, float *y_values, float *result, float x) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure we don't access out of bounds
    if (idx >= 1) return;

    float dx0 = x - x_values[0];
    float dx1 = x - x_values[1];
    float dx2 = x - x_values[2];

    __syncthreads(); // Missing barrier

    float l0 = dx1 * dx2 / (dx0 * dx1);
    float l1 = dx0 * dx2 / (dx1 * dx0);
    float l2 = dx0 * dx1 / (dx2 * dx0);

    result[idx] = y_values[0] * l0 + y_values[1] * l1 + y_values[2] * l2;
}
