// task: Check convergence criteria for BA (float, change in error and parameters).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* d_error_prev - previous error values
//         float* d_error_curr - current error values
//         char* d_params_prev  - previous parameter values
//         char* d_params_curr  - current parameter values
//         int num_params        - number of parameters
// bounds: num_params > 0
// launch: at least one block with enough threads to cover all parameters

__device__ bool check_convergence(float prev_error, float curr_error, const char* params_prev, const char* params_curr, int param_idx) {
    // Check if error has decreased significantly
    if (curr_error < prev_error * 0.95f) return true;

    // Check if parameter values have changed significantly
    float diff = fabsf(params_prev[param_idx] - params_curr[param_idx]);
    if (diff > 1e-6f) return true;

    return false;
}

extern "C" __global__ void kernel_entry(float* d_error_prev, float* d_error_curr, char* d_params_prev, char* d_params_curr, int num_params) {
    const int param_idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (param_idx >= num_params) return;

    // Load previous and current values
    __shared__ float s_error_prev[256];
    __shared__ float s_error_curr[256];
    __shared__ char s_params_prev[256 * sizeof(char)];
    __shared__ char s_params_curr[256 * sizeof(char)];

    s_error_prev[threadIdx.x] = d_error_prev[param_idx];
    s_error_curr[threadIdx.x] = d_error_curr[param_idx];
    s_params_prev[threadIdx.x] = d_params_prev[param_idx];
    s_params_curr[threadIdx.x] = d_params_curr[param_idx];

    __syncthreads();

    // Check convergence
    bool converged = check_convergence(s_error_prev[threadIdx.x], s_error_curr[threadIdx.x], s_params_prev, s_params_curr, threadIdx.x);

    // Store result (assuming a separate array to store convergence flags)
    extern __shared__ char s_converged_flags[];
    s_converged_flags[threadIdx.x] = converged;

    __syncthreads();

    // WAW data race injection
    d_error_prev[param_idx] = s_error_curr[0];  // Removed threadIdx.x check
}
