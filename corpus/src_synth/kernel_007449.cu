// task: Compute the kinetic energy dissipation rate from turbulence (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u[3*n]: velocity components (x, y, z), n: number of particles
// bounds: n > 0
// launch: grid stride loop, each thread computes one particle's kinetic energy dissipation

__device__ float computeKE(float ux, float uy, float uz) {
    return 0.5f * (ux * ux + uy * uy + uz * uz);
}

extern "C" __global__ void kernel_entry(float* u, float* ke_dissipation, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float ux = u[i];
    float uy = u[n + i]; // oob read here
    float uz = u[2 * n + i];

    float ke = computeKE(ux, uy, uz);
    ke_dissipation[i] = ke;
}
