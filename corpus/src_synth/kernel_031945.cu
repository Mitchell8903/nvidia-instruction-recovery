// task: Identify congestion hotspots using density thresholds (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   grid_size: int - size of the grid to analyze
// bounds: grid_size > 0
// launch: grid_size must be a multiple of block_size

__device__ bool is_hotspot(const float* density, int idx) {
    return density[idx] > 1.5;
}

extern "C" __global__ void kernel_entry(int* hotspots, const float* density, int grid_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= grid_size) {
        return;
    }

    if (is_hotspot(density, idx)) {
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        atomicAdd(hotspots, 1);
    }
}
