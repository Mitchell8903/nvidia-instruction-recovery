// task: Identify tau-leptons from their decay products (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   px: float - x momentum of the particle
//         py: float - y momentum of the particle
//         pz: float - z momentum of the particle
//         e:  float - energy of the particle
// bounds: px, py, pz, e are valid for all particle types
// launch: any grid/block size

extern "C" __global__ void kernel_entry(float* px, float* py, float* pz, float* e, int numParticles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    float p_squared = px[idx] * px[idx] + py[idx] * py[idx] + pz[idx] * pz[idx];
    float mass_squared = e[idx] * e[idx] - p_squared;

    // Check if the particle is a tau-lepton
    if (mass_squared > 0.7693f * mass_squared) {
        px[idx] = -px[idx]; // Injected WAW race: plain non-atomic write
        py[idx] = -py[idx];
        pz[idx] = -pz[idx];
        e[idx] = -e[idx];
    }
}
