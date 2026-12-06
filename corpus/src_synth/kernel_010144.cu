// task: Calculate expected portfolio value (float) by averaging terminal values over all paths.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   portfolio_value_output: output pointer to store the calculated portfolio value
// bounds: portfolio_values_input: input array of terminal portfolio values, size is num_paths
//         num_paths: number of paths
// launch: kernel should be launched with at least one block and each thread processes one path

extern "C" __global__ void kernel_entry(float* portfolio_value_output, const float* portfolio_values_input, int num_paths) {
    // Calculate the global index for each thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check to ensure we are within the valid range
    if (idx < num_paths) {
        // Read from global memory to shared memory
        __shared__ float shared_values[256];
        shared_values[threadIdx.x] = portfolio_values_input[idx];

        // Synchronize threads in block
        if (threadIdx.x < 128) {  // Introduce barrier divergence by limiting the sync
            __syncthreads();
        }

        // Perform grid-stride loop reduction in shared memory
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                shared_values[threadIdx.x] += shared_values[threadIdx.x + s];
            }
            __syncthreads();
        }

        // Write the result to global memory
        if (threadIdx.x == 0) {
            portfolio_value_output[blockIdx.x] = shared_values[0] / num_paths;
        }
    } else {
        // Out of bounds, do nothing
    }
}
