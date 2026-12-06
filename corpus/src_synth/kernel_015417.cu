// task: Calculate `float` particle-mesh force components using `__ldg`.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p_pos: float* - Particle positions
//         p_mass: float* - Particle masses
//         m_grid: float* - Mesh grid forces
//         nx, ny, nz: int - Grid dimensions
//         dx, dy, dz: float - Grid spacing
// bounds: 0 <= x < nx, 0 <= y < ny, 0 <= z < nz
// launch: (nx * ny * nz) / blockDim.x threads per block

__device__ void apply_force(float* p_pos, float* p_mass, float* m_grid, int i, int j, int k, int nx, int ny, int nz, float dx, float dy, float dz) {
    long long idx = (long long)i * nx * ny + j * nx + k;
    float x = __ldg(p_pos + 3 * idx);
    float y = __ldg(p_pos + 3 * idx + 1);
    float z = __ldg(p_pos + 3 * idx + 2);
    float mass = __ldg(p_mass + idx);

    float fx = 0, fy = 0, fz = 0;

    for (int dx_off = -1; dx_off <= 1; ++dx_off) {
        int nx_idx = i + dx_off;
        if (nx_idx < 0 || nx_idx >= nx) continue;
        float x_grid = __ldg(m_grid + 3 * (nx_idx * ny * nz + j * nx + k));

        for (int dy_off = -1; dy_off <= 1; ++dy_off) {
            int ny_idx = j + dy_off;
            if (ny_idx < 0 || ny_idx >= ny) continue;
            float y_grid = __ldg(m_grid + 3 * (nx_idx * ny * nz + ny_idx * nx + k));

            for (int dz_off = -1; dz_off <= 1; ++dz_off) {
                int nz_idx = k + dz_off;
                if (nz_idx < 0 || nz_idx >= nz) continue;
                float z_grid = __ldg(m_grid + 3 * (nx_idx * ny * nz + ny_idx * nx + nz_idx));

                float dx_vec = x - (nx_idx * dx);
                float dy_vec = y - (ny_idx * dy);
                float dz_vec = z - (nz_idx * dz);

                float dist_sq = dx_vec * dx_vec + dy_vec * dy_vec + dz_vec * dz_vec;
                if (dist_sq > 0) {
                    float inv_dist = rsqrtf(dist_sq);
                    fx += x_grid * mass * inv_dist;
                    fy += y_grid * mass * inv_dist;
                    fz += z_grid * mass * inv_dist;
                }
            }
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
    m_grid[3 * idx] += fx;
    m_grid[3 * idx + 1] += fy;
    m_grid[3 * idx + 2] += fz;
}

extern "C" __global__ void kernel_entry(float* p_pos, float* p_mass, float* m_grid, int nx, int ny, int nz, float dx, float dy, float dz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nx * ny * nz) return;

    apply_force(p_pos, p_mass, m_grid, i / (nx * ny), (i / nx) % ny, i % nx, nx, ny, nz, dx, dy, dz);
}
