// task: Warp-level sum reduction for trace segments using `__shfl_down_sync`, single precision
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // Initialize shared memory
    extern __shared__ float sdata[];
    sdata[tid] = (i < n) ? input[i] : 0.0f;
    if (tid < blockDim.x / 2) { __syncthreads(); } // Divergent barrier

    // Warp-level sum reduction
    for (int s = blockDim.x / 4; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write result for this block to global memory
    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
