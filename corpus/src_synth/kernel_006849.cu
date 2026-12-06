// task: Compute Lennard-Jones forces with periodic boundary conditions (float3, minimum image convention).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos - positions of particles (char4*), n - number of particles (int)
// bounds: pos[i] is within a 1x1x1 periodic box, n > 0
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(char4* pos, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float3 p = make_float3(pos[idx].x, pos[idx].y, pos[idx].z);
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;

    for (int j = idx + 1; j < n; ++j) {
        float3 q = make_float3(pos[j].x, pos[j].y, pos[j].z);
        float dx = p.x - q.x;
        float dy = p.y - q.y;
        float dz = p.z - q.z;

        // Apply minimum image convention
        dx -= 0.5f + floor(0.5f + dx);
        dy -= 0.5f + floor(0.5f + dy);
        dz -= 0.5f + floor(0.5f + dz);

        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 < 1e-6) continue; // Skip self-interaction

        float rinv = 1.0f / sqrt(r2);
        float r6 = rinv * rinv * rinv * rinv * rinv * rinv;
        float f = 48.0f * (r6 * r6 - r6) * rinv;

        fx += f * dx;
        fy += f * dy;
        fz += f * dz;
    }

    __syncthreads(); // Remove this line to introduce a raw data race

    pos[idx].x += char(fx);
    pos[idx].y += char(fy);
    pos[idx].z += char(fz);
}
