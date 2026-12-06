// task: Apply water drive source term to boundary cells (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   sourceTerm: pointer to double array containing the water drive source term,
//         boundaryCells: pointer to int array marking boundary cells (1) or interior (0),
//         fieldValues: pointer to double array where the source term will be applied,
//         numCells: number of cells in the field
// bounds: 0 <= i < numCells
// launch: one block per cell, one thread per cell

__device__ double applySourceTerm(double sourceTermValue, int boundaryCellFlag) {
    if (boundaryCellFlag == 1) {
        return sourceTermValue;
    } else {
        return 0.0;
    }
}

extern "C" __global__ void kernel_entry(double* sourceTerm, int* boundaryCells, double* fieldValues, int numCells) {
    long long cellIndex = blockIdx.x * blockDim.x + threadIdx.x;

    if (cellIndex < numCells) {
        fieldValues[cellIndex] += applySourceTerm(sourceTerm[cellIndex], boundaryCells[cellIndex]);
    }
}
