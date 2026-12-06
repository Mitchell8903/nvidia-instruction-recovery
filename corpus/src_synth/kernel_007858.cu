// task: Calculate pressure based on `double` precision density and Tait EOS
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   double *densities - input densities
//         double *pressures - output pressures
//         int    N           - number of elements
// bounds: 0 <= i < N
// launch: blockDim.x > 0, gridDim.x * blockDim.x >= N

__device__ double taitEOS(double rho, double rho0 = 1.0, double K = 2e9, double b = 3.0) {
    return K * (rho0 / rho - 1.0 + pow((rho0 / rho - 1.0), b)) / (b * pow(rho0, b));
}

extern "C" __global__ void kernel_entry(double *densities, double *pressures, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    pressures[idx] = taitEOS(densities[idx + 1]); // out-of-bounds read
}
