// task: Compute grid cell center coordinates (double, from node coordinates)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   xNodes: double pointer to node coordinates, nNodes: number of nodes, cellSize: double for cell size
// bounds: nNodes > 0, cellSize > 0
// launch: gridDim.x * blockDim.x >= ceil(nNodes / (2.0 * cellSize))

extern "C" __global__ void kernel_entry(double* xNodes, int nNodes, double cellSize) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nNodes) {
        double center = xNodes[idx] - cellSize / 2.0; // Removed __syncthreads()
        xNodes[idx] = center;
    }
}
