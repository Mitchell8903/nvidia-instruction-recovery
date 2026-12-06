// task: Direct N-body force with mixed-precision accumulation (float for force, double for sum).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float3 calculateForce(int i, const float3* __restrict__ pos, const double* __restrict__ mass, int n) {
    float3 force = {0.0f, 0.0f, 0.0f};
    for (int j = 0; j <= n; ++j) { // Out-of-bounds write
        if (i != j) {
            float dx = pos[j].x - pos[i].x;
            float dy = pos[j].y - pos[i].y;
            float dz = pos[j].z - pos[i].z;
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > 0.0f) {
                double inv_r3 = 1.0 / (r2 * sqrt(r2));
                force.x += static_cast<float>(mass[j] * dx * inv_r3);
                force.y += static_cast<float>(mass[j] * dy * inv_r3);
                force.z += static_cast<float>(mass[j] * dz * inv_r3);
            }
        }
    }
    return force;
}

extern "C" __global__ void kernel_entry(int n, const float3* __restrict__ pos, const double* __restrict__ mass, float3* __restrict__ forces) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < n) {
        forces[tid] = calculateForce(tid, pos, mass, n);
    }
}
