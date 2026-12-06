// task: Update `double` atmospheric pressure using hydrostatic balance.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   double* pressures - input/output array of atmospheric pressures
// bounds: pressures is a pointer to an array of at least n elements, where n >= 1
// launch: gridDim.x * blockDim.x == n

extern "C" __global__ void kernel_entry(double* pressures) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 0 || idx >= gridDim.x * blockDim.x) return;

    __shared__ double shared_pressure[1];
    shared_pressure[threadIdx.x] = pressures[idx];

    // Removed the syncthreads here
    // __syncthreads();

    if (threadIdx.x == 0) {
        // Apply hydrostatic balance formula: dP/dh = -ρg
        // For simplicity, assuming ρ = 1.225 kg/m³ and g = 9.81 m/s²
        double delta_h = 1.0; // height difference between layers
        double rho = 1.225;
        double g = 9.81;
        double dpdh = -rho * g;
        shared_pressure[0] += dpdh * delta_h;
    }

    __syncthreads(); // Added syncthreads here

    pressures[idx] = shared_pressure[threadIdx.x];
}
