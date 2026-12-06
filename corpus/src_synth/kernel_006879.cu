// task: Calculate kinetic energy of all particles (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p: pointer to positions array (x, y, z), v: pointer to velocities array (vx, vy, vz), m: pointer to masses array (m)
// bounds: p and v have the same size N, m has the same size N
// launch: each thread calculates kinetic energy for one particle

__device__ double kinetic_energy(double px, double py, double pz, double vx, double vy, double vz, double mass) {
    return 0.5 * mass * (vx * vx + vy * vy + vz * vz);
}

extern "C" __global__ void kernel_entry(const double* p, const double* v, const double* m, double* ke, int N) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    double px = p[tid];
    double py = p[N + tid]; // Race condition here
    double pz = p[2 * N + tid];

    double vx = v[tid];
    double vy = v[N + tid]; // Race condition here
    double vz = v[2 * N + tid];

    double mass = m[tid];

    ke[tid] = kinetic_energy(px, py, pz, vx, vy, vz, mass);
}
