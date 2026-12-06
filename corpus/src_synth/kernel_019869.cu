// task: Evaluate density matrix gradient for forces (double).
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ double distance(double x1, double y1, double z1, double x2, double y2, double z2) {
    return sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

__device__ void compute_gradient(double* __restrict__ forces, const double* __restrict__ positions, int n_atoms, double cutoff) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_atoms) return;

    for (int j = 0; j < n_atoms; ++j) {
        if (i == j) continue;
        double dx = positions[i*3] - positions[j*3];
        double dy = positions[i*3+1] - positions[j*3+1];
        double dz = positions[i*3+2] - positions[j*3+2];
        double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 < cutoff * cutoff) {
            double r = sqrt(r2);
            double f = 48.0 * ((1.0 / (r2 * r2)) - (1.0 / (r2 * r2 * r2))) * (r - cutoff);
            forces[i*3+2] += dz * f;  // Removed __syncthreads()
            forces[i*3+1] += dy * f;
            forces[i*3] += dx * f;
        }
    }
}

extern "C" __global__ void kernel_entry(double* __restrict__ forces, const double* __restrict__ positions, int n_atoms, double cutoff) {
    compute_gradient(forces, positions, n_atoms, cutoff);
}
