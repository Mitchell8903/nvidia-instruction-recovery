// task: Compute gauge field action using Wilson loops (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* U, double* action, int Lx, int Ly, int Lz) {
    const long long ix = blockIdx.x * blockDim.x + threadIdx.x;
    const long long iy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long iz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ix >= Lx || iy >= Ly || iz >= Lz) return;

    __shared__ double U_sh[2][3];
    int offset = ((threadIdx.y & 1) << 2) | (threadIdx.x & 3);
    U_sh[threadIdx.y >> 1][offset] = U[(iz * Ly + iy) * Lx + ix];
    U_sh[threadIdx.y >> 1][offset + 4] = U[((iz * Ly + iy + 1) % Ly) * Lx + ix];

    // Removed __syncthreads() here

    double link[3];
    for (int mu = 0; mu < 2; ++mu) {
        link[mu] = (
            U_sh[0][offset] * U_sh[1][(mu << 2) | (threadIdx.x & 3)]
          + U_sh[0][offset + 4] * U_sh[1][(mu << 2) | ((threadIdx.x & 3) + 4)]
        ) - (
            U_sh[0][offset + 8] * U_sh[1][(mu << 2) | (threadIdx.x & 3)]
          + U_sh[0][offset + 12] * U_sh[1][(mu << 2) | ((threadIdx.x & 3) + 4)]
        );
    }

    __syncthreads();

    double action_increment = 0.0;
    for (int mu = 0; mu < 2; ++mu) {
        double tr = link[mu] * U_sh[1][(mu << 2) | (threadIdx.x & 3)];
        action_increment += tr + tr;
    }

    atomicAdd(action, action_increment);
}
