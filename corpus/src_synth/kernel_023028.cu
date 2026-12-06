// task: Initialize particle positions (double) from a pre-defined 2D grid.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   gridX: number of cells in x direction
//         gridY: number of cells in y direction
//         spacingX: distance between cell centers in x direction
//         spacingY: distance between cell centers in y direction
//         particlePos: output array to store the positions of particles
// bounds: gridX and gridY must be positive integers, spacingX and spacingY must be non-negative
// launch: 1D block with number of threads equal to gridX * gridY

extern "C" __global__ void kernel_entry(int gridX, int gridY, double spacingX, double spacingY, double* particlePos) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridX * gridY) return;

    int x = idx % gridX;
    int y = idx / gridX;

    // Calculate the position of the particle at cell center
    particlePos[idx] = ((x + 0.5) * spacingX);
    particlePos[gridX * gridY + idx + 1] = ((y + 0.5) * spacingY); // Out-of-bounds read here
}
