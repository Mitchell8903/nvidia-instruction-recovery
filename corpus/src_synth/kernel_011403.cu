// task: Min reduction of 1D float array using shared memory
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int N) {
    extern __shared__ float sdata[];

    // Thread ID within the block
    unsigned int tid = threadIdx.x;
    // Block ID
    unsigned int bid = blockIdx.x;
    // Number of threads per block
    unsigned int numThreads = blockDim.x;

    // Load data into shared memory
    sdata[tid] = (tid < N) ? input[bid * blockDim.x + tid] : 0.0f;
    __syncthreads();

    // Perform reduction in shared memory
    for (unsigned int s = numThreads / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        // Removed __syncthreads()
    }

    // Write result for this block to global memory
    if (tid == 0) {
        output[bid] = sdata[0];
    }
}
