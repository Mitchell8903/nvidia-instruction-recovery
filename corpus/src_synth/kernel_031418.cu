// task: Update pressure based on material balance for compositional simulation (double, non-linear)
// injection_type: safe

#include <cuda_runtime.h>

// args:   dp_dt - double pointer to store updated pressures [ncomp * ncells]
//         q - double pointer to input rates [ncomp * ncells]
//         ncomp - number of components [1]
//         ncells - number of cells [>= 1]
// bounds: dp_dt and q are aligned with global memory
// launch: ncells per block, ceil(ncells / blockDim.x) blocks

__device__ void updatePressure(double* dp_dt, const double* q, int ncomp, int ncell) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ncell) return;

    for (int i = 0; i < ncomp; ++i) {
        dp_dt[i * ncell + idx] += q[i * ncell + idx];
    }
}

extern "C" __global__ void kernel_entry(double* dp_dt, const double* q, int ncomp, int ncells) {
    updatePressure(dp_dt, q, ncomp, ncells);
}
