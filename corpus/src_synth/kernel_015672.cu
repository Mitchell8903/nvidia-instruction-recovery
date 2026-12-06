// task: Compute `float` atmospheric surface layer sensible heat flux.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   T_in[gridDim.x]: input temperatures (K)
// bounds: gridDim.x > 0, blockDim.x > 0
// launch: Grid-stride loop with bounds-checking

__device__ float sensible_heat_flux(float T) {
    return 5.67e-8 * pow(T, 4); // Stefan-Boltzmann law for simplicity
}

extern "C" __global__ void kernel_entry(const float* T_in, float* Q_out) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x) return;

    __syncthreads(); // Remove this barrier to introduce the race
    Q_out[idx] = sensible_heat_flux(T_in[idx]);
}
