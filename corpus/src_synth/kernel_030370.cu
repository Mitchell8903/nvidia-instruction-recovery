// task: MoM fill impedance matrix element for piecewise linear basis (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x: input coordinate (float)
// bounds: 0 <= x <= 1
// launch: 1 block, any grid size

extern "C" __global__ void kernel_entry(float *output) {
    int idx = threadIdx.x;
    if (idx >= blockDim.x) return;

    float x = static_cast<float>(idx) / (blockDim.x - 1);
    
    // Piecewise linear basis function
    float basis_value;
    if (x < 0.5f) {
        basis_value = 2 * x;
    } else {
        basis_value = 2 * (1 - x);
    }
    
    output[idx] = basis_value;  // Remove __syncthreads() here to introduce WAR race
}
