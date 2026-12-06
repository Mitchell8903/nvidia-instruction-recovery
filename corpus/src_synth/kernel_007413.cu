// task: Evaluate the wall distance for turbulence models (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* distances, const float* u, const float* v, const float* w, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    int x = idx % nx;
    int y = (idx / nx) % ny;
    int z = idx / (nx * ny);

    float u_x = 0.0f, v_y = 0.0f, w_z = 0.0f;

    if (x > 0 && x < nx - 1) u_x = u[idx + 1] - u[idx];
    // Remove the synchronization barrier here
    // __syncthreads();
    if (y > 0 && y < ny - 1) v_y = v[idx + nx] - v[idx];
    if (z > 0 && z < nz - 1) w_z = w[idx + nx * ny] - w[idx];

    distances[idx] = sqrtf(u_x * u_x + v_y * v_y + w_z * w_z);
}
