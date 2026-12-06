// task: FDM for 2D Euler equations (compressible, double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_u: output field (u,v,p), d_v: input field (rho,u,v,e)
// bounds: grid size (nx, ny) must be multiples of block size (blockX, blockY)
// launch: 1D grid with blockDim.x = blockX, blockDim.y = blockY
extern "C" __global__ void kernel_entry(double* d_u, const double* d_v, int nx, int ny, int blockX, int blockY) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < nx && y < ny) {
        long long idx = y * nx + x;

        double rho = d_v[idx];
        double u = d_v[idx + nx * ny];
        double v = d_v[idx + 2 * nx * ny];
        double e = d_v[idx + 3 * nx * ny];

        double gamma = 1.4;
        double p = (gamma - 1) * (e - 0.5 * (u * u + v * v) / rho);

        if (threadIdx.x % 2 == 0) { __syncthreads(); }

        d_u[idx] = u;
        d_u[idx + nx * ny] = v;
        d_u[idx + 2 * nx * ny] = p;
    }
}
