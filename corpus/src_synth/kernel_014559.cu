// task: Generate uniform float numbers (LCG) per thread to global memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   seed: Initial seed for LCG, out: Output array to store generated floats
// bounds: 0 <= grid.x * blockDim.x < INT_MAX; 0 <= blockIdx.x * blockDim.y + threadIdx.y < size of out
// launch: gridDim.x * blockDim.x * gridDim.y * blockDim.z must match the size of out

__device__ float uniform_lcg(unsigned long long seed) {
    const unsigned long long a = 1664525;
    const unsigned long long c = 1013904223;
    return (float)((seed = a * seed + c) % UINT_MAX) / UINT_MAX;
}

extern "C" __global__ void kernel_entry(unsigned long long* seeds, float* out) {
    unsigned long long tid = blockIdx.x * blockDim.y * blockDim.z + threadIdx.y * blockDim.z + threadIdx.z;
    if (tid < gridDim.x * blockDim.x * gridDim.y * blockDim.z) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        out[tid] = uniform_lcg(seeds[tid]);
    }
}
