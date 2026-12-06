// task: Compute 3D kinetic energy dissipation rate (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u: velocity field, m: mass field, dt: time step, N: size of grid along each dimension
// bounds: 0 <= i < N, 0 <= j < N, 0 <= k < N
// launch: (N+32-1)/32, (N+32-1)/32, (N+32-1)/32

__device__ double kinetic_energy_dissipation(double u_x, double u_y, double u_z) {
    return 0.5 * (u_x * u_x + u_y * u_y + u_z * u_z);
}

extern "C" __global__ void kernel_entry(const double* u, const double* m, double* dissipation, int N, double dt) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    long long j = blockIdx.y * blockDim.y + threadIdx.y;
    long long k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i < N && j < N && k < N) {
        dissipation[i + j * N + k] = kinetic_energy_dissipation(u[i + j * N + k], u[N * N + i + j * N + k], u[2 * N * N + i + j * N + k]) * dt;
    }
}
