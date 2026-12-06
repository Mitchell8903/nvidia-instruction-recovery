// task: Compute forces using a cutoff-based spline interpolation for smooth potential (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   particles: array of particle positions and masses (double2)
// bounds: particles are within a 3D grid, indices are non-negative
// launch: requires at least one block with sufficient shared memory

__device__ double cubicSpline(double r) {
    if (r < 1.0) return 4.0 * r * r * r - 3.0 * r * r + 0.75;
    else if (r < 2.0) return -4.0 * r * r * r + 12.0 * r * r - 9.0 * r + 2.0;
    else return 0.0;
}

__device__ double distance(double2 p1, double2 p2) {
    double dx = p1.x - p2.x;
    double dy = p1.y - p2.y;
    return sqrt(dx * dx + dy * dy);
}

extern "C" __global__ void kernel_entry(double* forces, const double2* particles, long long numParticles, double cutoff) {
    extern __shared__ double sharedForces[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numParticles) return;

    double2 pos = particles[idx];
    double mass = 1.0; // Assuming unit mass for simplicity
    double fx = 0.0, fy = 0.0;

    for (long long i = 0; i < numParticles; ++i) {
        if (idx == i) continue;
        double2 posOther = particles[i];
        double r = distance(pos, posOther);
        if (r <= cutoff) {
            double force = mass * cubicSpline(r) / (r * r); // Assuming unit mass for simplicity
            fx += force * (pos.x - posOther.x) / r;
            fy += force * (pos.y - posOther.y) / r;
        }
    }

    sharedForces[threadIdx.x + 1] = fx; // Out-of-bounds write
    __syncthreads();

    if (threadIdx.x < blockDim.x / 2) {
        sharedForces[threadIdx.x] += sharedForces[threadIdx.x + blockDim.x / 2];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        forces[idx * 2] = sharedForces[0];
        forces[idx * 2 + 1] = sharedForces[1];
    }
}
