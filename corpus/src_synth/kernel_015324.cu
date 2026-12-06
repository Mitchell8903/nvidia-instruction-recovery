// task: Compute `double` Jeans instability criterion for dark matter.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_rhos: double* - pointer to density field
//        nCells: int   - number of cells in the grid
// bounds: nCells > 0
// launch: 1 block, nCells threads

extern "C" __global__ void kernel_entry(double* d_rhos, int nCells) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= nCells) return;

    double rho = d_rhos[tid];
    double drho = (tid > 0) ? d_rhos[tid - 1] : 0.0;
    double ddrho = (tid > 1) ? d_rhos[tid - 2] : 0.0; // Modified to access out-of-bounds element

    __syncthreads();

    double criterion = rho * (rho * drho - ddrho);

    __syncthreads();
}
