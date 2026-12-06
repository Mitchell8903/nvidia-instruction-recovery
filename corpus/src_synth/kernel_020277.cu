// task: Calculate Fermi-Dirac distribution at a given temperature (double, exponential evaluation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   T - Temperature in Kelvin (double)
// bounds: T > 0.0
// launch: All positive grid/block sizes are supported

__device__ double fermi_dirac(double energy, double T) {
    if (T <= 0.0) return 0.0;
    
    double beta = 1.0 / (T * 8.61734e-5);
    double exp_term = exp(-energy * beta);
    return 1.0 / (1.0 + exp_term);
}

extern "C" __global__ void kernel_entry(double* energies, int N, double T) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N && threadIdx.x % 2 == 0) { // Injected divergence
        energies[idx] = fermi_dirac(energies[idx], T);
    }
}
