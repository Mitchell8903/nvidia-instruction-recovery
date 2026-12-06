// task: Calculate value of American option at previous time step (double) given continuation values and exercise values.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* continuation_values, double* exercise_values, double* option_values, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Bounds check
    if (idx < 0 || idx >= n) return;

    // Load values
    __shared__ double s_values[256];
    s_values[threadIdx.x] = continuation_values[idx];
    __syncthreads();

    // Calculate option value
    double exercise_value = exercise_values[idx];
    double option_value = fmax(s_values[threadIdx.x], exercise_value);

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    // Store result
    option_values[idx] = option_value;
}
