// task: Restrict LGR solution to coarse grid (double, coarse grid values from fine)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   fineGridValues: double* - Pointer to fine grid values.
//         coarseGridValues: double* - Pointer to coarse grid values.
//         fineGridSize: int - Size of the fine grid.
//         coarseGridSize: int - Size of the coarse grid.
// bounds: fineGridSize must be a multiple of coarseGridSize.
// launch: 1D block, 1D grid with grid size equal to coarseGridSize

__device__ double restrict_value(double value) {
    return max(0.0, min(value, 1.0));
}

extern "C" __global__ void kernel_entry(const double* fineGridValues, double* coarseGridValues, int fineGridSize, int coarseGridSize) {
    int coarseIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (coarseIndex >= coarseGridSize) {
        return;
    }

    int fineStartIndex = coarseIndex * fineGridSize / coarseGridSize;
    double sum = 0.0;

    for (int i = 0; i < fineGridSize; ++i) {
        int fineIndex = fineStartIndex + i;
        if (fineIndex >= fineGridSize) {
            break;
        }
        sum += restrict_value(fineGridValues[fineIndex]);
    }

    coarseGridValues[coarseIndex] = sum / fineGridSize; // Removed __syncthreads() here
}
