// task: FEM compute electric field energy density (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float calcEnergyDensity(float E1, float E2, float E3) {
    return 0.5f * (E1 * E1 + E2 * E2 + E3 * E3);
}

extern "C" __global__ void kernel_entry(
    const float* E1, 
    const float* E2, 
    const float* E3, 
    float* energyDensity, 
    int numPoints) {
    
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints) return;

    energyDensity[idx] = calcEnergyDensity(E1[idx], E2[idx], E3[idx]);
}
