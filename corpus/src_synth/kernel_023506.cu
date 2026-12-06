// task: 2D SOR iteration for Laplace equation (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u_din: input grid, u_dout: output grid, nx: grid size x, ny: grid size y, omega: relaxation factor, iter: number of iterations
// bounds: 0 <= i < nx, 0 <= j < ny (excluding boundary points)
// launch: [nx/32 + 1]x[ny/32 + 1] with dynamic shared memory per block

extern "C" __global__ void kernel_entry(double* u_din, double* u_dout, int nx, int ny, double omega, int iter) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;

    __shared__ double s_u[32][32];

    if (i < nx - 1 && j < ny - 1) {
        s_u[threadIdx.y][threadIdx.x] = u_din[j * nx + i];
    } else {
        s_u[threadIdx.y][threadIdx.x] = 0.0;
    }

    for (int k = 0; k < iter; ++k) {
        if (i < nx - 1 && j < ny - 1) {
            u_dout[j * nx + i] = s_u[threadIdx.y][threadIdx.x] * (1.0 - omega)
                               + omega * (s_u[threadIdx.y + 1][threadIdx.x]
                                          + s_u[threadIdx.y - 1][threadIdx.x]
                                          + s_u[threadIdx.y][threadIdx.x + 1]
                                          + s_u[threadIdx.y][threadIdx.x - 1]) / 4.0;
        }
    }

    // Removed __syncthreads() here

    if (i < nx - 1 && j < ny - 1) {
        s_u[threadIdx.y][threadIdx.x] = u_dout[j * nx + i];
    }

    for (int k = iter; k > 0; --k) {
        if (i < nx - 1 && j < ny - 1) {
            u_dout[j * nx + i] = s_u[threadIdx.y][threadIdx.x] * (1.0 - omega)
                               + omega * (s_u[threadIdx.y + 1][threadIdx.x]
                                          + s_u[threadIdx.y - 1][threadIdx.x]
                                          + s_u[threadIdx.y][threadIdx.x + 1]
                                          + s_u[threadIdx.y][threadIdx.x - 1]) / 4.0;
        }
    }

    __syncthreads();

    if (i < nx - 1 && j < ny - 1) {
        u_dout[j * nx + i] = s_u[threadIdx.y][threadIdx.x];
    }
}
