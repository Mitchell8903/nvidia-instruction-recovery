// task: Compute forces with a switching function near cutoff (double, fused multiply-add).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   r: distance between particles, rcut2: cutoff squared, k1: force constant for r < rcut, k2: force constant for r > rcut
// bounds: r >= 0, rcut2 >= 0, k1, k2 are finite
// launch: grid-stride loop, no shared memory needed

__device__ double switching_function(double r2, double rcut2) {
    if (r2 < rcut2) return 1.0 - cos(M_PI * sqrt(r2 / rcut2)) / M_PI;
    return 0.0;
}

extern "C" __global__ void kernel_entry(double* forces, const double* positions, long long N, double rcut2, double k1, double k2) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const double* pos_i = &positions[idx * 3];
    // Remove the guard that serializes writes
    forces[idx * 3] = 0.0; // WAW race here, multiple threads can write to this address simultaneously
    forces[idx * 3 + 1] = 0.0;
    forces[idx * 3 + 2] = 0.0;

    for (long long j = 0; j < N; ++j) {
        if (j == idx) continue;

        const double* pos_j = &positions[j * 3];
        const double dx = pos_i[0] - pos_j[0];
        const double dy = pos_i[1] - pos_j[1];
        const double dz = pos_i[2] - pos_j[2];

        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > rcut2) continue;

        const double rinv = 1.0 / sqrt(r2);
        const double f = switching_function(r2, rcut2) * k1 * rinv * rinv * rinv * (3.0 - rinv * rinv);

        forces[idx * 3] += f * dx; // WAW race here
        forces[idx * 3 + 1] += f * dy; // WAW race here
        forces[idx * 3 + 2] += f * dz; // WAW race here
    }
}
