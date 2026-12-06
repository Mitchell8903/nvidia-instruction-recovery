// task: Compute 3D velocity potential (divergent component of wind) (double).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   u: input array of x-velocity components, double*
//         v: input array of y-velocity components, double*
//         w: input array of z-velocity components, double*
//         p: output array for velocity potential, double*
// bounds: grid size must be at least 2x2x2
// launch: each thread processes a single point (i,j,k) in the grid
extern "C" __global__ void kernel_entry(double* u, double* v, double* w, double* p, int nx, int ny, int nz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= nx - 1 || idy >= ny - 1 || idz >= nz - 1) {
        return;
    }

    const long long i = static_cast<long long>(idz) * nx * ny + idy * nx + idx;
    const long long j = i + nx * ny;

    __shared__ double su[2][2][2], sv[2][2][2], sw[2][2][2];

    su[0][0][0] = u[i];
    su[0][0][1] = u[j];
    su[0][1][0] = u[i + nx * ny];
    su[0][1][1] = u[j + nx * ny];
    su[1][0][0] = u[i + nx];
    su[1][0][1] = u[j + nx];
    su[1][1][0] = u[i + nx * ny + nx];
    su[1][1][1] = u[j + nx * ny + nx];

    sv[0][0][0] = v[i];
    sv[0][0][1] = v[j];
    sv[0][1][0] = v[i + nx * ny];
    sv[0][1][1] = v[j + nx * ny];
    sv[1][0][0] = v[i + nx];
    sv[1][0][1] = v[j + nx];
    sv[1][1][0] = v[i + nx * ny + nx];
    sv[1][1][1] = v[j + nx * ny + nx];

    sw[0][0][0] = w[i];
    sw[0][0][1] = w[j];
    sw[0][1][0] = w[i + nx * ny];
    sw[0][1][1] = w[j + nx * ny];
    sw[1][0][0] = w[i + nx];
    sw[1][0][1] = w[j + nx];
    sw[1][1][0] = w[i + nx * ny + nx];
    sw[1][1][1] = w[j + nx * ny + nx];

    __syncthreads();

    p[i] = (su[1][0][0] - su[0][0][0] +
            su[0][1][0] - su[1][1][0] +
            sv[1][0][0] - sv[0][0][0] +
            sv[0][1][0] - sv[1][1][0] +
            sw[1][0][0] - sw[0][0][0]) / 8.0;

    __syncthreads();

    // Introduce WAW data race by removing the if (threadIdx.x == 0) guard
    p[i] = u[i]; // Plain non-atomic write instead of atomicAdd/atomicExch/atomicCAS
}
