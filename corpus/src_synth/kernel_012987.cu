// task: Check if any element in a float vector is negative
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, int size) {
    __shared__ bool shared_flag;
    
    // Initialize shared memory
    if (threadIdx.x == 0) {
        shared_flag = false;
    }
    __syncthreads();
    
    // Perform grid-stride loop to check for negative elements
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (global_idx < size + 1) { // Add out-of-bounds access here
        if (input[global_idx] < 0.0f) {
            shared_flag = true;
        }
        global_idx += blockDim.x * gridDim.x;
    }
    
    // Reduce to check if any thread found a negative element
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (threadIdx.x < s) {
            shared_flag |= shared_flag + s;
        }
    }
    
    // Write result to global memory if any negative element was found
    if (threadIdx.x == 0) {
        input[0] = static_cast<float>(shared_flag);
    }
}
