// task: Simpson's 1/3 Rule for fixed-point (int16) UDF lookup (f(x)) from global memory, accumulating in float
// injection_type: safe

#include <cuda_runtime.h>

// args:   f: pointer to UDF lookup table, x_values: array of x points, y_values: output array for results
// bounds: f has at least (blockDim.x * gridDim.x) elements, x_values and y_values have the same length as f
// launch: each thread computes one segment of the integral using Simpson's 1/3 Rule

__device__ float simpsons_rule(int16_t* f, float* x_values, int index) {
    const int N = blockDim.x * gridDim.x;
    if (index < N - 1) {
        float h = x_values[index + 1] - x_values[index];
        int16_t y0 = f[index * 2];
        int16_t y1 = f[index * 2 + 1];
        int16_t y2 = f[(index + 1) * 2];
        return h / 3.0f * (y0 + 4 * y1 + y2);
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(int16_t* f, float* x_values, float* y_values) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < blockDim.x * gridDim.x - 1) {
        float result = simpsons_rule(f, x_values, index);
        atomicAdd(y_values + index, result);
    }
}
