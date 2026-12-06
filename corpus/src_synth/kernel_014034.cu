// task: Float 1D Vector Sum Reduction (block-level shared memory)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: Pointer to input vector of floats, n: Size of the vector
// bounds: n > 0
// launch: At least one block with at least two threads

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    extern __shared__ float sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (i < n) {
        sdata[tid] = input[i];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        // Missing synchronization barrier here
    }

    if (tid < 32) {
        for (unsigned int s = 16; s > 0; s >>= 1) {
            if (tid < s) {
                sdata[tid] += sdata[tid + s];
            }
            __syncthreads();
        }
    }

    // Write result for this block to global memory
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
