// task: MLEM backprojection, int, atomic accumulation for count data
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   sino_in [input sinogram], proj_count [output projection count]
// bounds: sino_in and proj_count are allocated with sufficient size for the given grid and block dimensions
// launch: 1D grid, 1D block; grid.x * blockDim.x must equal the number of projections

extern "C" __global__ void kernel_entry(int* sino_in, int* proj_count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Introduce WAR data race by removing __syncthreads()
    atomicAdd(proj_count + idx, sino_in[idx]);
}
