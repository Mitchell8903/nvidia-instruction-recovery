// task: Max reduction of 1D float array storing index of max element
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data - input 1D array of floats
// bounds: input_size > 0, power of two for simplicity in this example
// launch: grid size = (input_size + 255) / 256; block size = 256

__device__ float max_reduce(float a, float b) {
    return fmaxf(a, b);
}

extern "C" __global__ void kernel_entry(const float* input_data, float* output_max, int input_size) {
    extern __shared__ float sdata[];

    // Load data into shared memory
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < input_size) {
        sdata[tid] = input_data[i];
    } else {
        sdata[tid] = -__FLT_MAX__;
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = max_reduce(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        output_max[blockIdx.x] = sdata[0];
    }
}
