// task: Update saturation using a Godunov scheme (float, Riemann solver per face)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* d_u: input/output array of cell states
// bounds: 1D grid with at least 2 cells
// launch: gridDim.x * blockDim.x >= numCells - 1

extern "C" __global__ void kernel_entry(float* d_u) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > 0 && idx < gridDim.x * blockDim.x - 1) {
        float uL = d_u[idx];
        __syncthreads(); // Added synchronization barrier
        float uR = d_u[idx + 1];

        // Riemann solver to compute flux
        float flux = (uL + uR) / 2.0f;

        // Update cell state using Godunov scheme
        d_u[idx] += (flux - uL);
        d_u[idx + 1] -= (flux - uR);
    }
}
