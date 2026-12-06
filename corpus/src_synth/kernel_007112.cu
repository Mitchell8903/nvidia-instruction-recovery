// task: Apply PBC to particle positions using integer modulo arithmetic (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos: double pointer to particle positions, Lx: double periodic boundary condition length in x, Ly: double periodic boundary condition length in y
// bounds: pos is allocated with enough space for all particles, Lx and Ly are positive
// launch: grid stride loop, each thread handles one particle

__device__ void applyPBC(double& px, double& py, const double& Lx, const double& Ly) {
    px = px - Lx * floor(px / Lx);
    py = py - Ly * floor(py / Ly);
}

extern "C" __global__ void kernel_entry(double* pos, const int nParticles, const double Lx, const double Ly) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nParticles) return;

    applyPBC(pos[idx], pos[idx + nParticles + 1], Lx, Ly); // OOB write here
}
