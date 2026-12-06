// task: 2D FVM face flux calculation with cell-centered variables (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   iCell: current cell index
// bounds: 0 <= iCell < numCells, cells are indexed from left to right
// launch: any grid and block size
extern "C" __global__ void kernel_entry(int* cellID, double* u, double* flux, int numCells) {
    long long iCell = blockIdx.x * blockDim.x + threadIdx.x;
    if (iCell >= numCells) return;

    // Cell-centered variables
    double uLeft = u[iCell];
    double uRight = u[iCell + 1];

    // Calculate face flux using a simple upwind scheme
    double fluxValue = 0.5 * (uLeft + uRight);
    if (uRight > 0) {
        fluxValue = uRight;
    } else if (uLeft < 0) {
        fluxValue = uLeft;
    }

    // Store the result
    flux[iCell] = fluxValue;

    __syncthreads();
}
