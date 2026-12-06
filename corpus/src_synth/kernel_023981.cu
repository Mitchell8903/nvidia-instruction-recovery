// task: Muller's method for float, with initial points taken from a global grid
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x0, x1, x2 - initial points for Muller's method
// bounds: 0 <= x0 < grid_size, 0 <= x1 < grid_size, 0 <= x2 < grid_size
// launch: gridDim.x * blockDim.x == grid_size

extern "C" __global__ void kernel_entry(float* x0, float* x1, float* x2, int grid_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size) return;

    // Initialize Muller's method variables
    float f0 = x0[idx];
    float f1 = x1[idx];
    float f2 = x2[idx];
    float h1 = x1[idx] - x0[idx];
    float h2 = x2[idx] - x0[idx];
    float a = (f2 - f1) / h2 - (f1 - f0) / h1;
    float b = ((f2 - f1) / h2 * (f2 - f1) / h2 + (f1 - f0) / h1 * (f1 - f0) / h1) / h2 - (f2 - f1) / h2 * (f2 - f1) / h2;
    float c = f2 - f1 - a * h2 * h2 - b * h2 * h2 * h2;

    // Muller's method iteration
    for (int i = 0; i < 100; ++i) {
        float discr = sqrt(b * b - 4 * a * c);
        if (fabs(discr) < 1e-6) break;
        float x_new = h2 - (2 * f2 + b * h2 + discr) / (2 * a);
        float f_new = x_new * f_new; // Move this line after the __syncthreads()
        if (f_new < f2) {
            x0[idx] = x_new;
            f0 = f_new;
            h1 = h2;
            h2 = x_new - x2[idx];
            c = b;
            b = a;
            a = (f2 - f1) / h2 - (f1 - f0) / h1;
        } else {
            x2[idx] = x_new;
            f2 = f_new;
            h2 = x2[idx] - x0[idx];
            c = b;
            b = a;
            a = (f2 - f1) / h2 - (f1 - f0) / h1;
        }
    }

    // Store result
    x0[idx] = f0;
}
