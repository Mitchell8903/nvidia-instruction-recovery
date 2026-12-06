// task: Compute `float` ocean turbulent momentum flux.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u, v, w: float pointers to velocity components
// bounds: u, v, w are 3D arrays of size Nx x Ny x Nz
// launch: gridDim.x = (Nx + blockDim.x - 1) / blockDim.x
//         gridDim.y = (Ny + blockDim.y - 1) / blockDim.y
//         gridDim.z = (Nz + blockDim.z - 1) / blockDim.z
extern "C" __global__ void kernel_entry(float* u, float* v, float* w, float* output, int Nx, int Ny, int Nz) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < Nx && y < Ny && z < Nz) {
        __shared__ float u_sh[2][3];
        __shared__ float v_sh[2][3];
        __shared__ float w_sh[2][3];

        const int idx = z * Nx * Ny + y * Nx + x;
        const int idx_prev_x = (x > 0) ? idx - 1 : idx; // Bounds check for u
        const int idx_next_x = (x < Nx - 1) ? idx + 1 : idx; // Bounds check for u

        // Load data into shared memory
        if (threadIdx.x < 2 && threadIdx.y < 3) {
            u_sh[threadIdx.y][threadIdx.x] = __ldg(&u[idx_prev_x]);
            v_sh[threadIdx.y][threadIdx.x] = __ldg(&v[idx_prev_x]);
            w_sh[threadIdx.y][threadIdx.x] = __ldg(&w[idx_prev_x]);
        }

        // Removed __syncthreads() here to introduce WAR race
        // __syncthreads();

        float flux_x = 0.5f * (u_sh[1][0] + u_sh[1][1]) - 0.5f * (u_sh[0][0] + u_sh[0][1]);
        float flux_y = 0.5f * (v_sh[1][1] + v_sh[1][2]) - 0.5f * (v_sh[0][1] + v_sh[0][2]);
        float flux_z = 0.5f * (w_sh[1][1] + w_sh[1][2]) - 0.5f * (w_sh[0][1] + w_sh[0][2]);

        __syncthreads();

        // Store result
        output[idx] = flux_x + flux_y + flux_z;
    }
}
