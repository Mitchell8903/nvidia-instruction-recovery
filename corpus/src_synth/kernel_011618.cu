// task: Reduction to sum values from a gather list of float indices
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   values - input array of floats
// bounds: values size is at least the number of threads
// launch: grid-stride loop, all threads in block must have unique indices

extern "C" __global__ void kernel_entry(const float* values, float* result) {
    extern __shared__ float sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int bid = blockIdx.x;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (gid < blockDim.x) {
        sdata[tid] = 0.0f;
    } else {
        sdata[tid] = values[gid];
    }
    __syncthreads();

    // Reduction within block
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        *result = sdata[0];  // Injected write-after-write data race here
    }
}
