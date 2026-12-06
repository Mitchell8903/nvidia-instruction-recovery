// task: Evaluate int8 fitness with a specific fitness landscape function.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Pointer to the int8 data
// bounds: grid size matches block size, block size is 256
// launch: one thread per element

__device__ float fitness_function(int8_t x) {
    // Example fitness function: square of the value
    return static_cast<float>(x * x);
}

extern "C" __global__ void kernel_entry(int8_t* input, float* output, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Bounds check
    if (idx < 0 || idx >= num_elements) return;

    // Compute fitness
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    output[idx] = fitness_function(input[idx]);
}
