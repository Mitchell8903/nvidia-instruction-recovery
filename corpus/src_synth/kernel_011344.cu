// task: Sum reduction of 1D half array
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: float* - input array to reduce
// bounds: input size is a power of 2
// launch: gridDim.x * blockDim.x == input size
extern "C" __global__ void kernel_entry(float* input) {
    __shared__ float sdata[128];

    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Load shared memory with out-of-bounds read vulnerability
    sdata[tid] = (i <= blockDim.x * gridDim.x) ? input[i] : 0.0f; // Change '<' to '<='

    __syncthreads();

    // Sum reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        input[blockIdx.x] = sdata[0];
    }
}
