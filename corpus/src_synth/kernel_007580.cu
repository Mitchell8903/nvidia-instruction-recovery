// task: Compute viscosity force using L2 cache hints for particle data access (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   p_x: x positions of particles [n]
//         p_y: y positions of particles [n]
//         p_z: z positions of particles [n]
//         v_x: x velocities of particles [n]
//         v_y: y velocities of particles [n]
//         v_z: z velocities of particles [n]
// bounds: n > 0
// launch: grid stride loop, bounds checked

extern "C" __global__ void kernel_entry(float* p_x, float* p_y, float* p_z, float* v_x, float* v_y, float* v_z, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    __shared__ float sx, sy, sz;
    sx = sy = sz = 0.0f;

    // Compute local sum
    for (int i = 0; i < n; ++i) {
        float dx = p_x[idx] - p_x[i];
        float dy = p_y[idx] - p_y[i];
        float dz = p_z[idx] - p_z[i];
        sx += dx * dx;
        sy += dy * dy;
        sz += dz * dz;
    }

    // Accumulate local sums into global sum
    if (threadIdx.x == 0) {
        atomicAdd(&sx, sx);
        atomicAdd(&sy, sy);
        atomicAdd(&sz, sz);
    }
    __syncthreads();

    // Compute viscosity force
    float inv_n = 1.0f / n;
    v_x[idx] += (sx * inv_n - p_x[idx]) * 0.1f;
    v_y[idx] += (sy * inv_n - p_y[idx]) * 0.1f;
    v_z[idx] += (sz * inv_n - p_z[idx]) * 0.1f;
}
