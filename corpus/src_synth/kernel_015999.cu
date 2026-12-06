// task: Compute longwave radiation emission from surface temperature (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   T_s: surface temperature in Kelvin (float)
// bounds: none
// launch: grid-stride loop, no block shared memory required

extern "C" __global__ void kernel_entry(float* T_s) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) { // Introduce out-of-bounds read by changing '<' to '<='
        // Calculate longwave radiation emission
        const float sigma = 5.670374419e-8f; // Stefan-Boltzmann constant in W/m^2K^4
        T_s[idx] = sigma * pow(T_s[idx], 4);
    }
}
