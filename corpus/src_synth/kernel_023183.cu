// task: Midpoint Rule for double x squared (x^2) with global atomic sum with error estimation (Runge's rule)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   N: number of intervals, dx: step size, x_start: start value, x_end: end value, result: output array for results and errors
// bounds: N > 0, dx > 0, x_start < x_end
// launch: gridDim.x * blockDim.x >= N

__device__ double square(double x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(int N, double dx, double x_start, double* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        double x_mid = x_start + (idx + 0.5) * dx;
        double f_x_mid = square(x_mid);
        atomicAdd(result, f_x_mid); // Removed __syncthreads() here
    }
}
