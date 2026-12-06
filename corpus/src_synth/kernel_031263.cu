// task: Vector min reduction (float, global reduction)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = gridDim.x * blockDim.x;

    __shared__ float shared_min[256];
    float local_min = (idx < n) ? input[idx] : __FLT_MAX__;

    // Load data into shared memory
    int tid = threadIdx.x;
    if (tid < 256 && idx + tid < n) {
        shared_min[tid] = input[idx + tid];
    }
    __syncthreads();

    // Reduce within the block
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && tid + s < 256) {
            shared_min[tid] = fminf(shared_min[tid], shared_min[tid + s]);
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        output[blockIdx.x] = shared_min[0];
    }
}

// args:   input array of floats, output array of floats
// bounds: n >= 1, grid size and block size determine the number of blocks used
// launch: at least one block required; use grid-stride loops for larger datasets
