// task: Calculate `float` thermal pressure from ideal gas law.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   T: temperature in Kelvin, V: volume in cubic meters, N: number of moles
// bounds: T > 0, V > 0, N >= 1
// launch: grid-stride loop with no shared memory

extern "C" __global__ void kernel_entry(float* result, float T, float V, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Ideal gas law: P = nRT / V
        const float R = 8.31446f; // Gas constant in J/(mol·K)
        result[idx] = N * R * T / V; // Removed __syncthreads() here
    }
}
