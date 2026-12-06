// task: 3D Gauss-Seidel (odd-even coloring) for Poisson equation (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_u: output array, d_f: input array, nx: x dimension, ny: y dimension, nz: z dimension, dx2_inv: 1/(dx*dx), dy2_inv: 1/(dy*dy), dz2_inv: 1/(dz*dz)
// bounds: nx, ny, nz >= 3 (at least 3x3x3 grid required for odd-even coloring)
// launch: 3D grid with dimensions (nx/2+1)*(ny/2+1)*(nz/2+1) for odd-indexed elements and (nx/2)*(ny/2)*(nz/2) for even-indexed elements

extern "C" __global__ void kernel_entry(double* d_u, const double* d_f, int nx, int ny, int nz, double dx2_inv, double dy2_inv, double dz2_inv) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= nx || y >= ny || z >= nz) return;

    long long index = static_cast<long long>(z) * nx * ny + y * nx + x;

    double u_new;
    if ((x + y + z) % 2 == 0) {
        if (x > 0 && x < nx - 1 && y > 0 && y < ny - 1 && z > 0 && z < nz - 1) {
            u_new = (d_u[index] + d_u[index - 1] + d_u[index + 1] + d_u[index - nx] + d_u[index + nx] + d_u[index - nx * ny] + d_u[index + nx * ny]) * dx2_inv;
        } else {
            u_new = d_u[index];
        }
    } else {
        if (x > 0 && x < nx - 1 && y > 0 && y < ny - 1 && z > 0 && z < nz - 1) {
            u_new = (d_u[index] + d_u[index - 1] + d_u[index + 1] + d_u[index - nx] + d_u[index + nx] + d_u[index - nx * ny] + d_u[index + nx * ny]) * dy2_inv;
        } else {
            u_new = d_u[index];
        }
    }

    __syncthreads();

    if (x > 0 && x < nx - 1 && y > 0 && y < ny - 1 && z > 0 && z < nz - 1) {
        d_u[index] = u_new;
    }

    // Injected out-of-bounds read
    d_u[index + 1];
}
