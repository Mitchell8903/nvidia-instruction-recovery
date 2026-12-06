// task: Compute 3D horizontal advection of moisture using a flux-limited scheme (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   u: input array of velocities, shape (nz, nx, ny), float
//         w: input array of moistures, shape (nz, nx, ny), float
//         dwdx: output array of moisture advection in x-direction, shape (nz, nx, ny), float
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz
// launch: gridDim.x = (nx + blockDim.x - 1) / blockDim.x, 
//         gridDim.y = (ny + blockDim.y - 1) / blockDim.y,
//         blockDim.x * blockDim.y >= nz

__device__ float flux_limit(float ul, float ur) {
    float fmin = min(ul, ur);
    float fmax = max(ul, ur);
    return min(max(fmin, (3.0f * ul + ur) / 4.0f), max(fmin, (ul + 3.0f * ur) / 4.0f));
}

extern "C" __global__ void kernel_entry(const float* u, const float* w, float* dwdx) {
    long long k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= gridDim.x * blockDim.x) return;

    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= blockDim.y * gridDim.y) return;

    const int nx = blockDim.x * gridDim.x;
    const int ny = blockDim.y * gridDim.y;

    float dwdx_val = 0.0f;
    for (int j = 0; j < ny; ++j) {
        int idx_left = k * ny + j;
        int idx_right = idx_left + nx;

        if (idx_left >= 0 && idx_left < nx * ny && idx_right >= 0 && idx_right < nx * ny) {
            float u_left = u[idx_left];
            float u_right = u[idx_right];
            float w_left = w[idx_left];
            float w_right = w[idx_right];

            float flux_limited = flux_limit(u_left, u_right);
            dwdx_val += (flux_limited - w_left) * (u_right - u_left);
        }
    }

    // Removed __syncthreads() to introduce WAR data race
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        long long global_idx = k * ny + i;
        if (global_idx >= 0 && global_idx < nx * ny) {
            dwdx[global_idx] = dwdx_val / (nx * blockDim.y);
        }
    }
}
