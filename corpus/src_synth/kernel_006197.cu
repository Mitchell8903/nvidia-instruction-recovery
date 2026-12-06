// task: Simulate heat transfer between adjacent grid cells (float, using shared memory for halo exchange)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inGrid - input grid data, outGrid - output grid data
// bounds: 1D grid with at least 3 elements
// launch: grid size (N), block size (1)

__device__ void exchangeHalo(float* inGrid, float* outGrid) {
    extern __shared__ float sharedGrid[];
    int idx = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (gid > 0 && gid < gridDim.x - 1) {
        sharedGrid[idx] = inGrid[gid];
    } else {
        sharedGrid[idx] = 0.0f; // Boundary condition
    }
    
    int n = gid % 2; // Example condition that causes divergence
    if (n == 0) { __syncthreads(); }

    // Simulate heat transfer to the left and right
    if (gid > 0 && gid < gridDim.x - 1) {
        outGrid[gid] = (sharedGrid[idx-1] + sharedGrid[idx] + sharedGrid[idx+1]) / 3.0f;
    }
}

extern "C" __global__ void kernel_entry(float* inGrid, float* outGrid) {
    exchangeHalo(inGrid, outGrid);
}
