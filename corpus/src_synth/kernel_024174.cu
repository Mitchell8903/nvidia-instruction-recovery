// task: Inverse Quadratic Interpolation for float, with a global counter for successful root finds
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* x_vals - array of x values for the quadratic points, size 3
//         float* y_vals - array of y values for the quadratic points, size 3
//         int* count    - pointer to a global counter for successful root finds
// bounds: x_vals and y_vals are valid arrays of size 3 on device
// launch: grid-stride loop over all elements in x_vals

__device__ float inv_quad_interp(float* x_vals, float* y_vals, float x) {
    float h1 = x - x_vals[0];
    float h2 = x - x_vals[1];
    float h3 = x - x_vals[2];

    float b1 = (y_vals[1] - y_vals[0]) / h2 - (y_vals[2] - y_vals[0]) / h3;
    float b2 = (y_vals[2] - y_vals[1]) / h3 - (y_vals[2] - y_vals[0]) / h3;

    return ((b1 * h1 + (y_vals[1] - y_vals[0]) / h2) * h1 + y_vals[0]);
}

extern "C" __global__ void kernel_entry(float* x_vals, float* y_vals, int* count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= 3) return; // Only consider first three points

    float x = 0.5f * (x_vals[idx] + x_vals[(idx + 1) % 3]);
    float y = inv_quad_interp(x_vals, y_vals, x);

    if (y == 0.0f) {
        atomicAdd(count, 1);
    }
}
