// task: Compute invariant mass of two-particle pairs (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p1x: x momentum of particle 1, p1y: y momentum of particle 1, p1z: z momentum of particle 1, p2x: x momentum of particle 2, p2y: y momentum of particle 2, p2z: z momentum of particle 2
// bounds: gridDim.x * blockDim.x particles
// launch: 1D launch with grid size equal to the number of particle pairs

__device__ double invariantMass(double p1x, double p1y, double p1z, double p2x, double p2y, double p2z) {
    double px = p1x + p2x;
    double py = p1y + p2y;
    double pz = p1z + p2z;
    double e1 = sqrt(p1x * p1x + p1y * p1y + p1z * p1z);
    double e2 = sqrt(p2x * p2x + p2y * p2y + p2z * p2z);
    double E = e1 + e2;
    return sqrt(E * E - px * px - py * py - pz * pz);
}

extern "C" __global__ void kernel_entry(double* p1x, double* p1y, double* p1z, double* p2x, double* p2y, double* p2z, double* masses) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        masses[idx] = invariantMass(p1x[idx], p1y[idx], p1z[idx], p2x[idx], p2y[idx], p2z[idx]);
    }
}
