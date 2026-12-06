// task: Evaluate shortwave `float` solar constant and its variability.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* output, int size - where to store results and how many elements
// bounds: size > 0
// launch: grid-stride loop, linear global memory access
extern "C" __global__ void kernel_entry(float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    // Example calculation of solar constant variability
    float solar_constant_base = 1360.8; // W/m^2
    float variability_factor = sinf(idx * M_PI / static_cast<float>(size));
    output[idx] = variability_factor; // Injected vulnerability: non-atomic write instead of atomic operation
}
