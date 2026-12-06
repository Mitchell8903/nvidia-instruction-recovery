// task: Compute Coulombic forces in a non-periodic 3D system (float3, direct sum).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p: positions of particles, f: force on each particle, q: charges of particles, n: number of particles
// bounds: n > 0
// launch: blockIdx.x * blockDim.x + threadIdx.x < n

__device__ float3 calculate_force(float3 pos1, float3 pos2, float q1, float q2) {
    float r = sqrtf(pos1.x*pos1.x + pos1.y*pos1.y + pos1.z*pos1.z);
    if (r == 0.0f) return make_float3(0.0f, 0.0f, 0.0f); // Avoid division by zero
    float f = q1 * q2 / (4.0f * 3.141592653589793f * r);
    return make_float3(f * pos2.x / r, f * pos2.y / r, f * pos2.z / r);
}

extern "C" __global__ void kernel_entry(float3* p, float3* f, float* q, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float3 force = make_float3(0.0f, 0.0f, 0.0f);
    for (int j = 0; j < n; ++j) {
        int i = idx; // Introduce out-of-bounds read by using incorrect index
        if (i == j) continue;
        float3 f_ij = calculate_force(p[idx], p[j], q[i], q[j]);
        force.x += f_ij.x;
        force.y += f_ij.y;
        force.z += f_ij.z;
    }
    f[idx] = force;
}
