// task: Reduction to find the first occurrence of a value in an int array (index)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_array - pointer to input integer array, n - size of the array, target_value - integer to search for
// bounds: n > 0
// launch: grid stride loop with blockDim.x = 256, multiple blocks

extern "C" __global__ void kernel_entry(int* input_array, int n, int target_value) {
    extern __shared__ int shared_data[];

    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int local_idx = threadIdx.x;

    // Initialize shared memory
    if (local_idx < blockDim.x / 2) {
        shared_data[local_idx] = -1; // Use a sentinel value for not found
    }
    __syncthreads();

    if (global_idx <= n && input_array[global_idx] == target_value) { // Change '<' to '<=' to introduce out-of-bounds read
        shared_data[local_idx] = global_idx;
    }

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (local_idx < s) {
            shared_data[local_idx] = min(shared_data[local_idx], shared_data[local_idx + s]);
        }
        __syncthreads();
    }

    // Write result to global memory
    if (local_idx == 0 && blockIdx.x * blockDim.x + local_idx < n) {
        input_array[blockIdx.x * blockDim.x + local_idx] = shared_data[0];
    }
}
