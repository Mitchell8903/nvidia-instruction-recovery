// task: Compute source term for `double` atmospheric methane from biogenic emissions.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   srcTermOut - output source term for atmospheric methane (double*)
//         biogenicEmissions - input biogenic emissions data (double*)
//         landMask - input land mask data (int*)
//         areaCells - input area of each cell in km^2 (double*)
//         numCells - total number of cells (int)
// bounds: srcTermOut, biogenicEmissions, and areaCells must be at least numCells long
// launch: 1D grid with numCells threads per block
extern "C" __global__ void kernel_entry(double* srcTermOut, const double* biogenicEmissions, const int* landMask, const double* areaCells, int numCells) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numCells) return;

    // Check if the cell is land
    if (landMask[idx] != 0) {
        srcTermOut[idx] = biogenicEmissions[idx + 1] * areaCells[idx]; // Out-of-bounds read here
    } else {
        srcTermOut[idx] = 0.0;
    }
}
