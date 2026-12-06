// task: Reduction of bitwise NOR for 1D `unsigned int` array
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input array, n: number of elements
// bounds: n > 0, in is valid for [0..n-1]
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(unsigned int* in, unsigned int* out, int n) {
    __shared__ unsigned int shared_data[32];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (idx < n) {
        shared_data[tid] = ~in[idx];  // Bitwise NOR operation
    } else {
        shared_data[tid] = 0;         // Initialize unused elements to avoid undefined behavior
    }
    
    // Introduce barrier divergence by moving the sync inside an if branch
    if (tid < 16) {  // Change this condition to introduce divergence
        __syncthreads();
    }

    // Reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < blockDim.x) {
            shared_data[tid] &= shared_data[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        out[blockIdx.x] = shared_data[0];
    }
}
