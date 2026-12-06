// task: Compute effective stress for geomechanical model (double, total stress - pore pressure)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void compute_effective_stress(double* total_stress, double* pore_pressure, double* effective_stress, int idx) {
    effective_stress[idx] = total_stress[idx] - pore_pressure[idx];
}

extern "C" __global__ void kernel_entry(double* total_stress, double* pore_pressure, double* effective_stress, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size && threadIdx.x % 2 == 0) { // Divergence introduced here
        compute_effective_stress(total_stress, pore_pressure, effective_stress, idx);
    }
}
