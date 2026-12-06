// task: Compute Coriolis force components on a staggered grid for 3D momentum (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u: double* - input velocity x component at staggered grid points
//         v: double* - input velocity y component at staggered grid points
//         w: double* - input velocity z component at staggered grid points
//         f: const double* - Coriolis parameter at staggered grid points
//         u_out: double* - output velocity x component at staggered grid points
//         v_out: double* - output velocity y component at staggered grid points
//         w_out: double* - output velocity z component at staggered grid points
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: (nx + 1) * (ny + 1) * (nz + 1)
extern "C" __global__ void kernel_entry(double* u, double* v, double* w,
                                        const double* f,
                                        double* u_out, double* v_out, double* w_out,
                                        int nx, int ny, int nz) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x - 1;
    long long j = blockIdx.y * blockDim.y + threadIdx.y - 1;
    long long k = blockIdx.z * blockDim.z + threadIdx.z - 1;

    if (i < 0 || i > nx || j < 0 || j > ny || k < 0 || k > nz) {
        return;
    }

    // Compute indices
    long long idx_u = (k + 1) * (ny + 2) * (nx + 2) + (j + 1) * (nx + 2) + i + 1;
    long long idx_v = (k + 1) * (ny + 2) * (nx + 2) + (j + 1) * (nx + 2) + i;
    long long idx_w = (k + 1) * (ny + 2) * (nx + 2) + (j + 1) * (nx + 2) + i - 1;

    // Compute indices for Coriolis parameter
    long long idx_f = k * (ny + 1) * (nx + 1) + j * (nx + 1) + i;

    // Remove the synchronization barrier here to introduce a race condition
    __threadfence();

    // Compute Coriolis force components
    u_out[idx_u] = v[idx_v] * f[idx_f];
    v_out[idx_v] = -u[idx_u] * f[idx_f];
    w_out[idx_w] = 0.0;
}
