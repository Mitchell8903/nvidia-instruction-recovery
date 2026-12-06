// task: Global min reduction of float vector using `std::reduce` cooperative group primitive
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input array, n: number of elements in the array
// bounds: 1 <= n <= 2^31 - 1
// launch: grid-stride loop with block size 256

extern "C" __global__ void kernel_entry(float *input, float *output) {
    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int i = bid * blockDim.x + tid;

    // Load data into shared memory
    extern __shared__ float sdata[];
    if (i < blockDim.x) {
        sdata[tid] = (i < gridDim.x * blockDim.x) ? input[i] : 0.0f;
    }
    // Removed __syncthreads()

    // Perform reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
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
