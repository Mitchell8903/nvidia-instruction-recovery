// task: Calculate particle transverse momentum (pT = sqrt(px^2+py^2)) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   particles: float4* - pointer to array of particles, each with px, py, pz, energy
// bounds: grid size matches number of particles, block size determines threads per particle
// launch: 1D launch, gridDim.x * blockDim.x must equal the total number of particles

extern "C" __global__ void kernel_entry(float4* particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float px = particles[idx].x;
    float py = particles[idx].y;
    float pT = sqrtf(px * px + py * py);

    // WAW data race vulnerability
    particles[idx].y = pT;  // Remove atomicExch to cause a write-after-write race
}
