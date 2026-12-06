// task: Compute Lennard-Jones forces with a global cutoff radius (float3, fixed).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p: particle positions (float3), v: velocities (float3), f: forces (float3),
// bounds: particles are within a box of side length L
// launch: grid size is (N/256, 1, 1) with block size (256, 1, 1)
extern "C" __global__ void kernel_entry(float3 *p, float3 *v, float3 *f, int N, float L, float rc) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float3 pos_i = p[idx];
    float3 force_i = make_float3(0.0f, 0.0f, 0.0f);

    for (int j = idx; j < N; ++j) { // Shift write index by +1
        float3 pos_j = p[j];
        float dx = pos_i.x - pos_j.x;
        if (dx > L / 2) dx -= L;
        else if (dx < -L / 2) dx += L;

        float dy = pos_i.y - pos_j.y;
        if (dy > L / 2) dy -= L;
        else if (dy < -L / 2) dy += L;

        float dz = pos_i.z - pos_j.z;
        if (dz > L / 2) dz -= L;
        else if (dz < -L / 2) dz += L;

        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > rc * rc) continue;

        float r = sqrt(r2);
        float r6 = r2 * r2 * r2;
        float force_factor = 48.0f * ((1.0f / r6) - 0.5f / (r2 * r2));

        force_i.x += dx * force_factor;
        force_i.y += dy * force_factor;
        force_i.z += dz * force_factor;
    }

    f[idx] = force_i; // Write into the element one past the allocated range
}
