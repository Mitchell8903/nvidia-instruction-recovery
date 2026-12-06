// task: JFA propagation with stencil-like shared memory access pattern (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input array of floats, size n
// bounds: gridDim.x * blockDim.x must be at least n
// launch: 1D block and grid sizes

__device__ float stencil_access(float* sharedMem, int idx) {
    return sharedMem[idx];
}

extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    extern __shared__ float s_mem[];

    // Load data into shared memory
    if (gid < n) {
        s_mem[tid] = input[gid];
    }

    __syncthreads();

    // Apply stencil operation using shared memory
    if (tid % 2 == 0 && gid >= 1 && gid < n - 1) { // Divergent thread divergence at barrier
        output[gid] = 0.5f * (stencil_access(s_mem, tid - 1) + stencil_access(s_mem, tid + 1));
    } else {
        output[gid] = input[gid];
    }
}
