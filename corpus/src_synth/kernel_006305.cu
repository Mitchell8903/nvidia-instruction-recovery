// task: Evaluate electron density from wave functions (double, `rho = sum_i |psi_i|^2`)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   psi: double pointer to wave functions, rho: double pointer to electron density, N: total number of electrons
// bounds: psi is assumed to be a 1D array with at least N elements, rho is a 1D array with at least 1 element
// launch: grid size must be at least 1, block size must be at least 1

__device__ double square(double x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(double* psi, double* rho, int N) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(N)) {
        return;
    }
    
    atomicAdd(rho, square(psi[index]));  // Original line

    // Injected out-of-bounds write
    psi[index + 1] = 0.0;  // Write into the element one past the allocated range
}
