// task: Calculate average fitness of a float population using a block-level reduction.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pop_ptr: pointer to the fitness population array (float)
// bounds: gridDim.x * blockDim.x == number of individuals in the population
// launch: any grid and block size
extern "C" __global__ void kernel_entry(float* pop_ptr) {
    extern __shared__ float sdata[];

    // Load shared memory
    long long tid = threadIdx.x;
    if (tid < blockDim.x) {
        sdata[tid] = pop_ptr[blockDim.x * blockIdx.x + tid]; // OOB READ: Change to pop_ptr[blockDim.x * blockIdx.x + tid + 1]
    }
    __syncthreads();

    // Block-level reduction
    for (long long s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        pop_ptr[blockIdx.x] = sdata[0];
    }
}
