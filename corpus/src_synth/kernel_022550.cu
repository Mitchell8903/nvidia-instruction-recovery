// task: Pheromone matrix update using __ldcs for cached read, global write (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dst(float*): Destination pheromone matrix, src(float*): Source pheromone matrix, factor(float): Update factor
// bounds: 0 <= i < gridDim.x * blockDim.x && 0 <= j < gridDim.y * blockDim.y
// launch: 1D grid, 1D block

__device__ float lds_read(const float* src, int idx) {
    extern __shared__ float sdata[];
    sdata[threadIdx.x] = src[idx]; // Out-of-bounds read here if idx == gridDim.x * blockDim.x
    __syncthreads();
    return sdata[threadIdx.x];
}

extern "C" __global__ void kernel_entry(float* dst, const float* src, float factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    dst[idx] += lds_read(src, idx) * factor;
}
