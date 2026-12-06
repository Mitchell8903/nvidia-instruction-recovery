// task: Inverse Quadratic Interpolation for float, with a check for numerical stability
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float safe_sqrt(float x) {
    return (x > 0) ? sqrtf(x) : 0;
}

__device__ float inverse_quadratic_interpolation(float x1, float f1, float x2, float f2, float x3, float f3) {
    float a = (f1 / (x1 - x2)) - (f1 / (x1 - x3));
    float b = (f2 / (x2 - x1)) - (f2 / (x2 - x3));
    float c = (f3 / (x3 - x1)) - (f3 / (x3 - x2));

    float det = a * b - c;
    if (det == 0) {
        return (x1 + x2 + x3) / 3; // Return the midpoint if determinant is zero for numerical stability
    }

    float dx = (-c / det) * safe_sqrt(4 * a * c - b * b);
    float root = (b * dx / (2 * a)) + (x1 + x2 + x3) / 3;

    return root;
}

extern "C" __global__ void kernel_entry(float* output, const float* x_vals, const float* y_vals, int n_points) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_points - 2) {
        float x1 = x_vals[idx];
        float f1 = y_vals[idx];
        float x2 = x_vals[idx + 1];
        float f2 = y_vals[idx + 1];
        float x3 = x_vals[idx + 2];
        float f3 = y_vals[idx + 2];

        output[idx] = inverse_quadratic_interpolation(x1, f1, x2, f2, x3, f3);
    }
}
