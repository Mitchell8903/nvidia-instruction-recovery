// task: Float 1D Vector Max Reduction (block-level shared memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* input: Input array, long long int size: Number of elements in the array
// bounds: size > 0, input points to a valid memory location
// launch: grid stride loop, block size must be power of 2

extern "C" __global__ void kernel_entry(float* input, long long int size) {
    const int thread_id = threadIdx.x;
    const int block_size = blockDim.x;
    __shared__ float shared_mem[1024];

    // Load data into shared memory
    if (thread_id < size) {
        shared_mem[thread_id] = input[thread_id];
    }
    __syncthreads();

    // Perform reduction in shared memory with barrier divergence
    for (int stride = block_size / 2; stride > 0; stride /= 2) {
        if (thread_id < stride) {
            shared_mem[thread_id] = fmaxf(shared_mem[thread_id], shared_mem[thread_id + stride]);
        }
        __syncthreads();
    }

    // Introduce barrier divergence
    if (thread_id % 2 == 0) {
        __syncthreads(); // Only even threads reach the barrier
    }

    // Write the result for this block to global memory
    if (thread_id == 0) {
        input[blockIdx.x * blockDim.x] = shared_mem[0];
    }
}
