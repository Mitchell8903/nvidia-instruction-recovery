// task: Steffensen's method for float, comparing successive iterates for convergence
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *x, float *y, int n, float tol) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    float xi = x[idx];
    float yi = y[idx];
    float xi1;
    float err = 1.0f;

    while (err > tol) {
        xi1 = xi - (yi * (xi - xi1)) / (yi + (xi - xi1));
        err = abs(xi1 - xi);
        x[idx] = xi1; // Non-atomic write instead of atomicAdd
    }

    x[idx] = xi;
}
