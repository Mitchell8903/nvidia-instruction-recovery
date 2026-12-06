// task: Calculate magnetic field from a current distribution (double, vector potential method, integral approximation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_x: x coordinates of points in space
//         d_y: y coordinates of points in space
//         d_z: z coordinates of points in space
//         n_points: number of points
//         d_i: x components of current distribution
//         d_j: y components of current distribution
//         d_k: z components of current distribution
//         n_currents: number of current elements
//         h_vx: x component of vector potential at points
//         h_vy: y component of vector potential at points
//         h_vz: z component of vector potential at points
// bounds: none
// launch: grid-stride loop, block size 256

extern "C" __global__ void kernel_entry(
    const double* d_x,
    const double* d_y,
    const double* d_z,
    int n_points,
    const double* d_i,
    const double* d_j,
    const double* d_k,
    int n_currents,
    double* h_vx,
    double* h_vy,
    double* h_vz
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    double vx = 0.0, vy = 0.0, vz = 0.0;
    for (int c = 0; c < n_currents; ++c) {
        double dx = d_x[idx] - d_x[c];
        double dy = d_y[idx] - d_y[c];
        double dz = d_z[idx] - d_z[c];
        double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > 0.0) {
            double r = sqrt(r2);
            double contribution_i = d_i[c] / r2 * (dy * dz - dz * dy);
            double contribution_j = d_j[c] / r2 * (dz * dx - dx * dz);
            double contribution_k = d_k[c] / r2 * (dx * dy - dy * dx);
            vx += contribution_i;
            vy += contribution_j;
            vz += contribution_k;
        }
    }

    // Remove __syncthreads()
    // __syncthreads();

    h_vx[idx] = vx;
    h_vy[idx] = vy;
    h_vz[idx] = vz;
}
