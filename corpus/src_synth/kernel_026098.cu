// task: Evaluate log-probability for a conditional dependence network (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   log_prob: output array to store log-probabilities
// bounds: gridDim.x * blockDim.x must be at least the size of the data
// launch: 1D launch configuration with gridDim.x = number_of_data_points, blockDim.x = threads_per_block

extern "C" __global__ void kernel_entry(float* log_prob, const float* input) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) { // Out-of-bounds write: change "<" to "<="
        // Example operation: log-probability calculation
        // Replace this with actual log-probability computation logic
        log_prob[idx] = -input[idx];
    }
}
