// task: Synchronous machine saturation function evaluation (f(E_fd), double, texture interpolation)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   E_fd: input energy value to be saturated
// bounds: E_fd is a floating-point value within [-10, 10]
// launch: Grid-stride loop with dynamic shared memory usage

extern "C" __global__ void kernel_entry(double* output, const double* E_fd, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double e_value = E_fd[idx];

    // Shared memory for interpolation
    extern __shared__ double s_data[];
    double x = 0.5 * (e_value + 10.0);
    int idx_x = int(x);
    double frac = x - idx_x;

    if (idx_x < 2 || idx_x > 7) {
        output[idx] = e_value;
    } else {
        // Interpolation using linear method
        double y0 = s_data[idx_x - 2];
        double y1 = s_data[idx_x - 1];
        double y2 = s_data[idx_x];
        double y3 = s_data[idx_x + 1];

        double interpolated_value = (y0 * (-frac) + y1 * (1.0 + frac)) * (-0.5) +
                                     (y1 * (-frac) + y2 * (1.0 + frac)) * (0.5);

        output[idx] = interpolated_value;
    }
}

__device__ void load_shared_memory(double* E_fd, int n, double* s_data, int num_threads) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        s_data[threadIdx.x] = E_fd[idx];
    }
    // Removed __syncthreads() to introduce WAR data race
}
