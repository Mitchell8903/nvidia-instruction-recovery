// task: Set Dirichlet boundary conditions for a European call FDM grid (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   g -- input/output grid of floats
// bounds: n -- size of the grid
// launch: 1D block, 1D grid
extern "C" __global__ void kernel_entry(float* g, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        if (idx == 0 || idx == n - 1) {
            g[idx] = 0.0f; // Dirichlet boundary condition
        }
    }

    __syncthreads(); // Add a synchronization barrier here to fix the race
}
