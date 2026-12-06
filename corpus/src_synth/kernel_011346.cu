// task: Sum reduction of 1D `unsigned int` array
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const unsigned int* input, unsigned int* output, size_t N) {
    extern __shared__ unsigned int sdata[];
    
    // Thread ID within block and grid
    const size_t tid = threadIdx.x;
    const size_t bid = blockIdx.x;
    const size_t bdimx = blockDim.x;

    // Load data into shared memory
    if (tid < N) {
        sdata[tid] = input[tid];
    } else {
        sdata[tid] = 0;
    }
    __syncthreads();

    // Perform reduction within block
    for (size_t s = bdimx / 2; s > 0; s >>= 1) {
        if (tid < s && tid % 2 == 0) {  // Introduce barrier divergence
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        output[bid] = sdata[0];
    }
}
