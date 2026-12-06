// task: Apply historical matching adjustments to parameters (double, modify properties based on history)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   params: pointer to double array of parameters to be adjusted
// bounds: params is at least size max_params
// launch: grid-stride loop over params

__device__ double apply_adjustment(double param, const double* history, int idx) {
    // Example adjustment logic: scale by the sum of history values at specified indices
    return param * (history[idx] + history[idx + 1]);
}

extern "C" __global__ void kernel_entry(double* params, const double* history, int max_params, int history_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= max_params) return;

    // Bounds check for history access
    if (history_size < 2) return; // Assuming at least two elements in history for simplicity

    double adjusted_param = apply_adjustment(params[idx], history, idx % history_size);
    params[idx] = adjusted_param;

    // Introducing barrier divergence vulnerability
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
