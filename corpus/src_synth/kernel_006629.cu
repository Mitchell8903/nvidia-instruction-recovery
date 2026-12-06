// task: Compute Coulombic forces in a 2D periodic system (float2, Ewald summation).
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float2 distance(float2 p1, float2 p2) {
    float dx = p1.x - p2.x;
    float dy = p1.y - p2.y;
    return make_float2(dx, dy);
}

__device__ float force_magnitude(float q1, float q2, float2 r) {
    float r_squared = r.x * r.x + r.y * r.y;
    if (r_squared == 0.0f) return 0.0f; // Avoid division by zero
    return q1 * q2 / r_squared;
}

extern "C" __global__ void kernel_entry(float2* x, float2* y, char* z, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float2 total_force = make_float2(0.0f, 0.0f);
    for (int j = 0; j < n; ++j) {
        if (j == idx) continue;
        float2 r = distance(x[idx], x[j]);
        total_force.x += r.x * force_magnitude(z[idx], z[j], r);
        total_force.y += r.y * force_magnitude(z[idx], z[j], r);
    }

    y[idx] = total_force;
}
