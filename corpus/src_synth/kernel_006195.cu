// task: Compute pressure from density using ideal gas law (float, `P = rho * R * T`)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* output - array to store computed pressures
//        const float* input_rho - array of densities
//        const float* input_T - array of temperatures
// bounds: input arrays are of size N, output array is also of size N
// launch: 1D grid, 1D block, gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* output, const float* input_rho, const float* input_T) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {
        float rho = input_rho[idx];
        float T = input_T[idx];
        if (rho > 0.0f && T > 0.0f) {
            output[idx] = rho * 8.31446261815324f * T; // R is approximately 8.31446261815324 J/(mol·K)
        } else {
            output[idx] = -1.0f; // Error indicator
        }
    }
}
