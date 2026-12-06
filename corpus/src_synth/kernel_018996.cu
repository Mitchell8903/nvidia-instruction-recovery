// task: Horn-Schunck update step (u, v, half, fixed alpha)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* u, float* v,
    const float* fixed_u, const float* fixed_v,
    const float* half,
    int width, int height, float alpha) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = y * width + x;

        // Initialize shared memory
        __shared__ float u_sh[16][16];
        __shared__ float v_sh[16][16];
        __shared__ float half_sh[16][16];

        u_sh[threadIdx.y][threadIdx.x] = u[idx];
        v_sh[threadIdx.y][threadIdx.x] = v[idx];
        half_sh[threadIdx.y][threadIdx.x] = half[idx];

        __syncthreads();

        // Compute the gradient of u and v
        float gu_x = 0.5f * (u_sh[threadIdx.y][threadIdx.x + 1] - u_sh[threadIdx.y][threadIdx.x - 1]);
        float gv_x = 0.5f * (v_sh[threadIdx.y][threadIdx.x + 1] - v_sh[threadIdx.y][threadIdx.x - 1]);

        float gu_y = 0.5f * (u_sh[threadIdx.y + 1][threadIdx.x] - u_sh[threadIdx.y - 1][threadIdx.x]);
        float gv_y = 0.5f * (v_sh[threadIdx.y + 1][threadIdx.x] - v_sh[threadIdx.y - 1][threadIdx.x]);

        // Compute the gradient of the half field
        float gh_x = 0.5f * (half_sh[threadIdx.y][threadIdx.x + 1] - half_sh[threadIdx.y][threadIdx.x - 1]);
        float gh_y = 0.5f * (half_sh[threadIdx.y + 1][threadIdx.x] - half_sh[threadIdx.y - 1][threadIdx.x]);

        // Horn-Schunck update step
        u[idx] = threadIdx.y == 0 ? u_sh[threadIdx.y][threadIdx.x] - alpha * (
            gu_x * (fixed_u[idx] - u[idx]) +
            gv_x * (fixed_v[idx] - v[idx]) +
            gh_x / 2.0f + gh_y * half_sh[threadIdx.y][threadIdx.x]
        ) : u[idx];

        v[idx] = threadIdx.y == 0 ? v_sh[threadIdx.y][threadIdx.x] - alpha * (
            gu_y * (fixed_u[idx] - u[idx]) +
            gv_y * (fixed_v[idx] - v[idx]) +
            gh_x * half_sh[threadIdx.y][threadIdx.x] + gh_y / 2.0f
        ) : v[idx];
    }
}
