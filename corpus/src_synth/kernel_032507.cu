// task: Electrostatic potential mapping (float, grid-based, PME)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   charge_ptr: float*, pointer to charge array
// bounds: charge_ptr points to an array of size N charges at least
// launch: grid and block sizes must be such that blockIdx.x * blockDim.x + threadIdx.x < N

__device__ float calculateElectrostaticPotential(float charge, float dx) {
    return charge / dx;
}

extern "C" __global__ void kernel_entry(const float* charge_ptr, float* potential_ptr, const float dx) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) {
        return;
    }

    float charge = charge_ptr[idx];
    float potential = calculateElectrostaticPotential(charge, dx);

    // Remove __syncthreads()
    // potential_ptr[idx] = potential;  // Race condition here
}
