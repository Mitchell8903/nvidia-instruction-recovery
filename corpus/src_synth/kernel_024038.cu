// task: Ridders' method for double, with a maximum number of interval reductions
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x1, x2, f1, f2, max_iterations
// bounds: 0 <= max_iterations <= 256
// launch: grid-stride loop with max_iterations blocks

__device__ double ridders_step(double x1, double f1, double x2, double f2) {
    if (f1 * f2 > 0.0) return -1.0; // No root in this interval
    double h = x2 - x1;
    double s1 = log(fabs(f2 / f1));
    for (int i = 0; i < 5; ++i) {
        double delta = pow(10, -i);
        double x3 = x1 + h * (s1 - delta) / (s1 - delta * s1);
        if (x3 <= x2 && x3 >= x1) {
            return x3;
        }
    }
    return -1.0; // Fallback to no root
}

extern "C" __global__ void kernel_entry(double* x1, double* f1, double* x2, double* f2, int* max_iterations, double* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    int iterations = min(max_iterations[idx], 256);
    for (int i = 0; i < iterations; ++i) {
        double x3 = ridders_step(x1[idx], f1[idx], x2[idx], f2[idx]);
        if (x3 != -1.0) {
            result[idx] = x3; // Removed atomicExch to introduce WAW race
            break;
        }
    }
}
