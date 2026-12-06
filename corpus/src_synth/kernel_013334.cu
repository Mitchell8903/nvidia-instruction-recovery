// task: Compute cell centers for a structured grid (float3)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   gridDimX: number of cells in x direction
// bounds: gridDimX > 0
// launch: none
extern "C" __global__ void kernel_entry(int gridDimX, float3 *cellCenters) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDimX) return;

    // Compute cell center
    cellCenters[idx].x = idx + 0.5f; __syncthreads(); // Remove this barrier
    cellCenters[idx].y = 0.0f;
    cellCenters[idx].z = 0.0f;
}
