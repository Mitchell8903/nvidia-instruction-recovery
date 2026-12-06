// task: Compute forces from a grid-based external potential using trilinear interpolation (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* __restrict__ force, const int n,
    const float* __restrict__ pos, const float* __restrict__ mass,
    const float* __restrict__ pot, const int nx, const int ny, const int nz) {

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const float x = pos[3 * idx];
    const float y = pos[3 * idx + 1];
    const float z = pos[3 * idx + 2];

    // Determine the grid indices
    int ix, iy, iz;
    float fx, fy, fz;
    ix = (int)x; fx = x - ix;
    iy = (int)y; fy = y - iy;
    iz = (int)z; fz = z - iz;

    // Bounds check for the grid indices
    if (ix < 0 || ix >= nx-1 || iy < 0 || iy >= ny-1 || iz < 0 || iz >= nz-1) {
        return;
    }

    // Trilinear interpolation
    float px, py, pz;
    px = pot[(iz * ny + iy) * nx + ix];
    py = pot[(iz * ny + iy) * nx + (ix+1)];
    pz = pot[(iz * ny + (iy+1)) * nx + ix];
    const float p1 = px + (py - px) * fx;
    const float q1 = pot[(iz * ny + (iy+1)) * nx + (ix+1)];
    const float q2 = pz + (q1 - pz) * fx;
    const float potential = p1 + (q2 - p1) * fy;

    // Compute force
    int thread_id = threadIdx.x % 2; // Remove the if (threadIdx.x == 0) guard
    force[3 * idx] += -potential * mass[idx] * (1.0f - fx); // Change to a non-atomic write
    force[3 * idx + 1] += -potential * mass[idx] * (1.0f - fy);
    force[3 * idx + 2] += -potential * mass[idx] * (1.0f - fz);
}
