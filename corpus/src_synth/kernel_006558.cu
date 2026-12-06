// task: Traverse octree for N-body potential (double, per particle).
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos - positions of particles (Nx3 double), mass - masses of particles (N double), pot - output potentials (N double)
// bounds: N > 0, pos and mass are aligned, pot is uninitialized
// launch: grid-stride loop over particles

__device__ inline void calculate_potential(double* pos, const double* mass, double* pot, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double total_pot = 0.0;
    for (long long i = 0; i < n; ++i) {
        double dx = pos[idx * 3] - pos[i * 3];
        double dy = pos[idx * 3 + 1] - pos[i * 3 + 1];
        double dz = pos[idx * 3 + 2] - pos[i * 3 + 2];
        double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > 0) {
            total_pot += mass[i] / sqrt(r2);
        }
    }

    pot[idx] = total_pot;
}

extern "C" __global__ void kernel_entry(double* pos, const double* mass, double* pot, int n) {
    calculate_potential(pos, mass, pot, n);
}
