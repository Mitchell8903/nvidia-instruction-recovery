// task: Project configuration into collision-free space using gradient descent (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   config_ptr: pointer to array of configurations, num_configs: number of configurations, step_size: step size for gradient descent, max_iterations: maximum number of iterations
// bounds: num_configs > 0, step_size > 0, max_iterations >= 1
// launch: num_blocks * block_size = grid_size, where grid_size is a multiple of the number of configurations

extern "C" __global__ void kernel_entry(float* config_ptr, int num_configs, float step_size, int max_iterations) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_configs) return;

    for (int iter = 0; iter < max_iterations; ++iter) {
        float grad = 0.0f;
        // Compute gradient here
        // Example: grad = computeGradient(config_ptr[index]);

        config_ptr[index] -= step_size * grad; // oob_write vulnerability
    }
}
