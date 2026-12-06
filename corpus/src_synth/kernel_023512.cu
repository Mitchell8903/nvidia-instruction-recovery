// task: 3D explicit RK2 for Wave equation (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_u: output array, double*; dt: time step, double; dx: spatial step, double;
// bounds: grid size (x, y, z) must be positive; d_u must have enough space for the result
// launch: 1D grid with block size 1

__device__ double laplacian(double u0, double u1, double u2, double u3, double u4, double u5, double dx2) {
    return (u0 - 2*u1 + u2) / dx2 + (u3 - 2*u4 + u5) / dx2;
}

extern "C" __global__ void kernel_entry(double* d_u, double dt, double dx) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < 1 || x >= gridDim.x - 1 ||
        y < 1 || y >= gridDim.y - 1 ||
        z < 1 || z >= gridDim.z - 1) {
        return;
    }

    double dx2 = dx * dx;
    double u0, u1, u2, u3, u4, u5;

    __shared__ double s_u[7][7][7];
    long long idx = (z * gridDim.y + y) * gridDim.x + x;

    // Load data into shared memory
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            for (int k = -3; k <= 3; ++k) {
                long long idx_offset = (z + k) * gridDim.y * gridDim.x + (y + j) * gridDim.x + (x + i);
                s_u[i+3][j+3][k+3] = d_u[idx_offset];
            }
        }
    }

    // Remove the syncthreads here to introduce a WAR race
    // __syncthreads();

    // Compute laplacian using shared memory
    u0 = s_u[0][0][0]; u1 = s_u[0][0][1]; u2 = s_u[0][0][2];
    u3 = s_u[0][1][0]; u4 = s_u[0][1][1]; u5 = s_u[0][1][2];

    double laplacian_value = laplacian(u0, u1, u2, u3, u4, u5, dx2);

    // Update the output array
    d_u[idx] += dt * laplacian_value;
}
