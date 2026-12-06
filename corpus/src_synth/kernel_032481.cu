// task: Dihedral force calculation (float, periodic potential, shared memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define PI 3.141592653589793f

__device__ float periodic_distance(float x, float y, float L) {
    float dx = x - y;
    if (dx > 0.5f * L) dx -= L;
    else if (dx < -0.5f * L) dx += L;
    return dx;
}

extern "C" __global__ void kernel_entry(float* positions, float* charges, float* forces, int n, float L) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    __shared__ float shared_positions[32][3];
    
    shared_positions[threadIdx.y][threadIdx.x * 3] = positions[idx * 3 + 0];
    shared_positions[threadIdx.y][threadIdx.x * 3 + 1] = positions[idx * 3 + 1];
    shared_positions[threadIdx.y][threadIdx.x * 3 + 2] = positions[idx * 3 + 2];
    
    // Removed __syncthreads() here
    for (int j = 0; j < n; ++j) {
        if (j == idx) continue;

        float xj = shared_positions[j / 32][j % 32 * 3];
        float yj = shared_positions[j / 32][j % 32 * 3 + 1];
        float zj = shared_positions[j / 32][j % 32 * 3 + 2];

        float dx = periodic_distance(xj, positions[idx * 3 + 0], L);
        float dy = periodic_distance(yj, positions[idx * 3 + 1], L);
        float dz = periodic_distance(zj, positions[idx * 3 + 2], L);

        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 == 0.0f) continue;

        float r = __fsqrt_rn(r2);
        float k = 1.0f / r; // Assume spring constant K=1 for simplicity
        float f = -k * (r - 1.0f); // Dihedral potential

        fx += dx * f;
        fy += dy * f;
        fz += dz * f;
    }

    __syncthreads(); // Added back here, but moved too late for the race to be detected

    forces[idx * 3 + 0] = fx;
    forces[idx * 3 + 1] = fy;
    forces[idx * 3 + 2] = fz;
}
