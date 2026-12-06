// task: Calculate pressure from density using Tait equation of state (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_density: input density array, float*
//         o_pressure: output pressure array, float*
//         n_elements: number of elements in the arrays, int
// bounds: n_elements > 0
// launch: 1D grid-stride loop over n_elements

extern "C" __global__ void kernel_entry(float* d_density, float* o_pressure, int n_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elements) return;

    float density = d_density[idx];
    // Tait equation of state: P = (B / rho^3 - A / rho^2 + C) / (rho * (1 + B / (3 * rho^2)))
    float a = 0.5f; // example value for A
    float b = 0.4f; // example value for B
    float c = 1.0f; // example value for C

    if (density > 0) {
        float term1 = b / pow(density, 3);
        float term2 = a / pow(density, 2);
        float term3 = c;
        o_pressure[idx] = (term1 - term2 + term3) / (density * (1 + b / (3 * pow(density, 2))));
    } else {
        o_pressure[idx] = 0.0f; // handle zero or negative density
    }
}
