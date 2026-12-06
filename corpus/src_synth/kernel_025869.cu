// task: Generate normal floats and find the maximum using warp-level reduce.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* d_in - input array of floats
// bounds: none
// launch: 1D grid, block size must be power of two

extern "C" __global__ void kernel_entry(float* d_out, const float* d_in) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    extern __shared__ float s_data[];
    if (idx < blockDim.x) {
        s_data[tid] = d_in[idx];
    }
    __syncthreads();

    // Warp-level reduce to find the maximum
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] = max(s_data[tid], s_data[tid + s]);
        }
        if (tid == 0) { __syncthreads(); } // Introduce barrier divergence
    }

    // Write the result to global memory
    if (tid == 0) {
        d_out[blockIdx.x] = s_data[0];
    }
}
