// task: Perform a block-level reduction of float values using cooperative groups (float, cg::reduce)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data - pointer to an array of floats to reduce
// bounds: input_data points to at least 1 element
// launch: block size must be a power of 2
extern "C" __global__ void kernel_entry(float* input_data, float* output) {
    __shared__ float sdata[32];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    // Load data into shared memory
    if (i < gridDim.x * blockDim.x) {
        sdata[tid] = input_data[i];
    } else {
        sdata[tid] = 0.0f;
    }

    __syncthreads();

    // Introduce barrier divergence
    if (tid % 2 == 0) {
        __syncthreads();
    }

    // Reduce in shared memory using cooperative groups
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
