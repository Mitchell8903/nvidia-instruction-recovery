// task: Update polymer viscosity based on concentration and shear rate (double)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   c (concentration), gamma (shear rate)
// bounds: 0 <= c <= 1, 0 <= gamma
// launch: min(32, blockDim.x) x ceil(numElements / blockDim.x)

__device__ double viscosityModel(double c, double gamma) {
    // Example viscosity model: eta = 1 + 5 * c * (gamma ^ 0.6)
    return 1.0 + 5.0 * c * pow(gamma, 0.6);
}

extern "C" __global__ void kernel_entry(double* viscosity, double* concentration, double* shear_rate, int numElements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numElements) {
        double eta = viscosityModel(concentration[idx], shear_rate[idx]);
        // Injected WAW data race
        viscosity[idx] = 0.0; // Plain non-atomic write
        viscosity[idx] = eta; // Another plain non-atomic write
    }
}
