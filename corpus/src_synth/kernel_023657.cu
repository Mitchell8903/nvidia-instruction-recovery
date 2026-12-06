// task: 2D FDM for reaction-diffusion, multiple species (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_u1[2]: input/output for species 1 concentration field
//         d_u2[2]: input/output for species 2 concentration field
//         dx, dy: spatial step sizes in x and y directions
//         dt: time step size
// bounds: grid is 2D, each dimension has at least 3 elements
// launch: (gridDim.x * blockDim.x) == X, (gridDim.y * blockDim.y) == Y
extern "C" __global__ void kernel_entry(double* d_u1, double* d_u2,
                                        const double dx, const double dy, const double dt,
                                        int X, int Y) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 2 || x >= X - 1 || y < 2 || y >= Y - 1) return; // Boundary conditions

    double laplacian_u1 = (d_u1[(y-1)*X + x] + d_u1[(y+1)*X + x] +
                          d_u1[y*X + x-1] + d_u1[y*X + x+1] -
                          4 * d_u1[y*X + x]) / (dx * dx);

    double laplacian_u2 = (d_u2[(y-1)*X + x] + d_u2[(y+1)*X + x] +
                          d_u2[y*X + x-1] + d_u2[y*X + x+1] -
                          4 * d_u2[y*X + x]) / (dy * dy);

    double du1_dt = d_u1[y*X + x] + dt * (
        // Reaction term
        -d_u1[y*X + x] + d_u1[y*X + x] * d_u2[y*X + x]
    ) + dt * laplacian_u1;

    double du2_dt = d_u2[y*X + x] + dt * (
        // Reaction term
        d_u1[y*X + x] - d_u2[y*X + x]
    ) + dt * laplacian_u2;

    __syncthreads();

    d_u1[y*X + x] += du1_dt;
    d_u2[y*X + x] += du2_dt; // Out-of-bounds write here
}
