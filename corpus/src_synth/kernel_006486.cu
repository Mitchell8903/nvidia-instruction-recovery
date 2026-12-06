// task: Calculate Lennard-Jones potential for all pairs (double, global memory).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p1 - pointer to array of particles (double)
// bounds: p1 is allocated with sufficient space for nParticles elements
// launch: nParticles * nParticles launches, block size must accommodate particle index calculation

__device__ double lennard_jones(double r) {
    const double sigma = 3.0;
    const double epsilon = 1.0;
    return 4 * epsilon * ((sigma / r) * (sigma / r) * (sigma / r) - (sigma / r)) * (r < sigma);
}

extern "C" __global__ void kernel_entry(double* p1, int nParticles) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= nParticles || idy >= nParticles) return;

    double r = 0.0;
    // Calculate distance between particles
    for (int j = 0; j < nParticles; ++j) {
        double dx = p1[idx * 3] - p1[j * 3];
        double dy = p1[idx * 3 + 1] - p1[j * 3 + 1];
        double dz = p1[idx * 3 + 2] - p1[j * 3 + 2];
        r = sqrt(dx * dx + dy * dy + dz * dz);
        if (r == 0.0) continue; // Skip self-interaction
        if (threadIdx.x % 2 == 0) __syncthreads();
        double potential = lennard_jones(r);
        if (threadIdx.x % 2 != 0) __syncthreads();
    }
}
