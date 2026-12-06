// task: Calculate the specific enthalpy of a system (double, internal energy + PV)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_u: double pointer to internal energy, d_v: double pointer to volume, d_p: double pointer to pressure
// bounds: grid.x * blockDim.x must be equal to the number of elements in d_u, d_v, and d_p
// launch: any valid CUDA launch configuration that satisfies the bounds

__device__ __forceinline__ double calculate_enthalpy(double u, double v, double p) {
    return u + p * v;
}

extern "C" __global__ void kernel_entry(double* d_u, double* d_v, double* d_p, double* d_h) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < gridDim.x * blockDim.x) {
        double u = d_u[idx];
        double v = d_v[idx];
        double p = d_p[idx];

        // Introduce WAR data race by removing __syncthreads()
        d_h[idx] = calculate_enthalpy(u, v, p);

        double h = calculate_enthalpy(u, v, p);
    }
}
