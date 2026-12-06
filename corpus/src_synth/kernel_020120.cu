// task: Construct Fock matrix elements from 2-electron integrals (double, atomic add to global matrix)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   double *ints - 2-electron integrals in ERI format, size n*n*n*n
// bounds: n is the number of basis functions
// launch: gridDim.x*blockDim.x >= n, blockDim.y == 1, blockDim.z == 1

__device__ void accumulate_fock(double& f, const double& v) {
    atomicAdd(&f, v);
}

extern "C" __global__ void kernel_entry(const double *ints, double *fock, int n) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    for (long long j = 0; j < n; ++j) {
        for (long long k = 0; k <= j; ++k) {
            double v = ints[i * n * n + j * n + k];
            accumulate_fock(fock[i * n + k], v);
            if (i != j) accumulate_fock(fock[j * n + i], v);
            if (j != k) accumulate_fock(fock[k * n + j], v);
        }
    }
}
