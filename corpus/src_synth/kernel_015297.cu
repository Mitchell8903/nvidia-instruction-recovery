// task: Calculate `float` Lorentz force on PIC particles.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p: particle positions (x, y, z), v: velocities (vx, vy, vz), B: magnetic field (Bx, By, Bz)
// bounds: 0 <= i < N, where N is the number of particles
// launch: Grid stride loop over particles

__device__ float3 cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

extern "C" __global__ void kernel_entry(float* p, float* v, float* B, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= N) { // Out-of-bounds read: change "<" to "<="
        float3 pos = make_float3(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]);
        float3 vel = make_float3(v[i * 3], v[i * 3 + 1], v[i * 3 + 2]);
        float3 magField = make_float3(B[i * 3], B[i * 3 + 1], B[i * 3 + 2]);

        float3 force = cross(vel, magField);
        force.x *= 0.5f; // Lorentz factor for simplicity
        force.y *= 0.5f;
        force.z *= 0.5f;

        v[i * 3] = vel.x + force.x;
        v[i * 3 + 1] = vel.y + force.y;
        v[i * 3 + 2] = vel.z + force.z;
    }
}
