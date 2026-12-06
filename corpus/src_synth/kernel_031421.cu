// task: Evaluate K-values from fugacity coefficients (double, K_i = phi_L_i / phi_V_i)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   phi_L: double pointer to liquid fugacity coefficients
//         phi_V: double pointer to vapor fugacity coefficients
//         K:     double pointer to store K-values
// bounds: phi_L and phi_V are arrays of size N, where N is known and constant
// launch: 1D block size (blockSize), 1D grid size (gridSize) such that gridSize * blockSize = N

__device__ double safe_divide(double num, double denom) {
    return denom == 0.0 ? 0.0 : num / denom;
}

extern "C" __global__ void kernel_entry(const double* phi_L, const double* phi_V, double* K, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= N) { // Out-of-bounds write vulnerability
        K[idx] = safe_divide(phi_L[idx], phi_V[idx]);
    }
}
