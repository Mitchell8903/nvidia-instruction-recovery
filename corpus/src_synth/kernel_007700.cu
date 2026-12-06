// task: Calculate pressure from density for WCSPH with specific gas constant (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   density: float* - input array of densities
//         press:   float* - output array of pressures
//         gamma:   float  - specific gas constant
// bounds: len(density) == len(press)
// launch: (len(density) + blockDim.x - 1) / blockDim.x

extern "C" __global__ void kernel_entry(float* density, float* press, float gamma) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float rho = density[idx];
        if (rho > 0.0f) {
            press[idx] = gamma * rho;
        } else {
            press[idx] = 0.0f; // Handle non-positive densities gracefully
        }
    }
}
