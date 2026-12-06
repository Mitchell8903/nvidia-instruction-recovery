// task: Sum reduction of 1D float array using shared memory for block-level sum
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to input float array, n: size of the array
// bounds: n must be a power of two
// launch: gridDim.x * blockDim.x must equal or exceed n
extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsz = blockDim.x;

    __shared__ float sdata[32];

    // Load data into shared memory
    if (tid < n) {
        sdata[tid] = input[tid];
    } else {
        sdata[tid] = 0.0f;
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (int s = bsz / 2; s > 31; s >>= 1) {
        if (tid < s && tid % 2 == 0) { // Divergent condition
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Last 32 threads perform final reduction
    if (tid < 32) {
        sdata[tid] += sdata[tid + 16];
        sdata[tid] += sdata[tid + 8];
        sdata[tid] += sdata[tid + 4];
        sdata[tid] += sdata[tid + 2];
        sdata[tid] += sdata[tid + 1];
    }
    __syncthreads();

    // Write result for this block to global memory
    if (tid == 0) {
        output[bid] = sdata[0];
    }
}
