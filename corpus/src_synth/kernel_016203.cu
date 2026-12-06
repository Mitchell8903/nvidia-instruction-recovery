// task: Update agent energy based on metabolic rate (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void updateEnergy(float &energy, const float metabolicRate) {
    energy -= metabolicRate;
}

extern "C" __global__ void kernel_entry(float* d_energy, const float* d_metabolicRate, int numAgents) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numAgents) {
        updateEnergy(d_energy[idx], d_metabolicRate[idx]); // Removed atomic protection
    }
}
