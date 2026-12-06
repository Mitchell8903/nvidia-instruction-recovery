// task: Generate event-level kinematic variables (e.g., total energy, px, py, pz) (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p: momentum vector per particle (4 floats per particle)
// bounds: p is a pointer to at least nParticles * 4 floats of momentum data
// launch: any valid grid/block size

__device__ double calculateTotalEnergy(const float* p, int idx) {
    double px = static_cast<double>(p[idx * 4]);
    double py = static_cast<double>(p[idx * 4 + 1]);
    double pz = static_cast<double>(p[idx * 4 + 2]);
    double mass = static_cast<double>(p[idx * 4 + 3]);
    return sqrt(px * px + py * py + pz * pz + mass * mass);
}

extern "C" __global__ void kernel_entry(double* totalEnergies, const float* p, int nParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= nParticles) {  // OOB write vulnerability
        double energy = calculateTotalEnergy(p, idx);
        atomicAdd(&totalEnergies[idx], energy);
    }
}
