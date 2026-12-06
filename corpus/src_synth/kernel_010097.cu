// task: Write final option price and its confidence interval (double) to global memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   final_price - [output] double pointer to store the final option price
// bounds: final_price must be a valid pointer to double on device and have enough space allocated
// launch: grid size x, block size y, shared mem per block 0

__device__ void write_to_global(double *final_price, double value) {
    // Ensure atomicity for writing to global memory
    atomicAdd(final_price, value);
}

extern "C" __global__ void kernel_entry(double *final_price) {
    // Initialize the shared memory if needed (not required in this simple case)
    __syncthreads();

    // Each thread writes its part of the result to global memory atomically
    double local_result = 0.0; // Local computation result for demonstration

    // Example: add a value to the local result
    atomicAdd(&local_result, 1.0); // Replace with actual computation

    // Inject barrier divergence by moving __syncthreads() inside an if statement
    int tid = threadIdx.x;
    if (tid < 32) {
        __syncthreads();
    }

    // Write the result atomically to ensure correctness under concurrent access
    write_to_global(final_price, local_result);
}
