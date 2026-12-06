// task: 2D Jacobi iteration with shared memory for current values, global for previous (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: pointer to current values, y: pointer to previous values, n: size of the matrix
// bounds: 0 <= i < n, 0 <= j < n
// launch: gridDim.x * blockDim.x >= n, gridDim.y * blockDim.y >= n

__device__ double interpolate(double a, double b) {
    return (a + b) / 2.0;
}

extern "C" __global__ void kernel_entry(double* x, const double* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < n && j < n) {
        double sum = 0.0;
        if (i > 0)     sum += y[(i-1)*n + j];
        if (j > 0)     sum += y[i*n + (j-1)];
        if (i < n-1)   sum += y[(i+1)*n + j];
        if (j < n-1)   sum += y[i*n + (j+1)];

        x[i*n + j] = interpolate(sum, y[i*n + j]);  // Removed atomic protection
    }
}
