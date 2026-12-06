// task: Calculate total thermal energy of the system (float, from specific heat).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   T - array of temperatures (float), n - number of elements in T
// bounds: T has at least n elements, n is positive
// launch: grid-stride loop over T

__device__ float calculate_energy(float specific_heat, float temperature) {
    return specific_heat * temperature;
}

extern "C" __global__ void kernel_entry(float* T, float specific_heat, float* total_energy, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < n) {
        float energy = calculate_energy(specific_heat, T[index]);
        // Injected WAW data race
        *total_energy = energy;  // Replaced atomicAdd with a non-atomic write
    }
}
