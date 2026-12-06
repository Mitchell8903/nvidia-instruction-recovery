// task: Calculate energy resolution for electromagnetic showers (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float calculateEnergyResolution(float showerEnergy) {
    // Simplified energy resolution formula
    return 0.1f * showerEnergy; // Example calculation
}

extern "C" __global__ void kernel_entry(float* input, float* output, int numShowers) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(numShowers)) {
        float energyResolution = calculateEnergyResolution(input[idx]);
        // Removed __syncthreads()
        output[idx] = energyResolution; // WAR data race
    }
}
