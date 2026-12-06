// task: CEM 1D prefix sum inclusive (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input array of float values, out: output array to store prefix sums
// bounds: grid size and block size must be equal
// launch: N = gridDim.x * blockDim.x elements

extern "C" __global__ void kernel_entry(float* in, float* out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x) return;

    // Initialize shared memory
    extern __shared__ float sdata[];
    sdata[threadIdx.x] = (idx < blockDim.x) ? in[idx] : 0.0f; // Removed bounds check
    __syncthreads();

    // Compute prefix sum within block
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result to output
    out[idx] = sdata[0];
}
