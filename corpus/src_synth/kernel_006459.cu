// task: SPH pressure force calculation using ideal gas EOS (float3, per particle).
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define MAX_PARTICLES 1024

__device__ float computePressure(float density, float eosConstant) {
    return eosConstant * density;
}

extern "C" __global__ void kernel_entry(float3* positions, float3* velocities, float densities[], 
                                        float pressures[], float eosConstants[], float h, int nparticles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nparticles) return;

    float3 pos = positions[idx];
    float3 vel = velocities[idx];
    float density = densities[idx];
    float eosConstant = eosConstants[idx];
    
    float pressure = computePressure(density, eosConstant);
    pressures[idx] = pressure; // WAW race: multiple threads can write to the same memory address here

    __syncthreads();
}
