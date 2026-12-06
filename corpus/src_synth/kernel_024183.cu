// task: False Position for double, using `__syncthreads()` for global memory synchronization
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* x, double* f_x, int n) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    // Initialize shared memory
    __shared__ double x_s[1024];
    __shared__ double f_x_s[1024];

    // Load data into shared memory with bounds checking
    int idx = tid / 512; // Assuming blockDim.x <= 512
    if (idx < n) {
        x_s[tid % 512] = x[idx];
        f_x_s[tid % 512] = f_x[idx];
    }

    // Perform False Position method with bounds checking
    double a = x_s[tid % 512 - 1];
    double fa = f_x_s[tid % 512 - 1];
    double b = x_s[tid % 512];
    double fb = f_x_s[tid % 512];

    if (fa * fb > 0) return; // No sign change, early exit

    double c = a - fa * (b - a) / (fb - fa);
    while (fabs(c - b) > 1e-7) {
        if (tid % 512 == 0 && idx < n - 1) {
            a = x_s[tid % 512];
            fa = f_x_s[tid % 512];
            b = x_s[tid % 512 + 1];
            fb = f_x_s[tid % 512 + 1];
        }
        __syncthreads();
        if (fa * fb > 0) break; // No sign change, exit loop

        c = a - fa * (b - a) / (fb - fa);
    }

    if (tid % 512 == 0 && idx < n - 1) {
        x_s[tid % 512] = c;
        f_x_s[tid % 512] = 0.0; // Set f(c) to 0
    }
    __syncthreads();

    // Write result back to global memory with bounds checking
    if (idx < n) {
        x[idx] = x_s[tid % 512];
        f_x[idx] = f_x_s[tid % 512];
    }
}
