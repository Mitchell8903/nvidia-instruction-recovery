// task: Compute pairwise Coulomb forces for charged particles (float, shared memory for particle positions)
// injection_type: safe

#include <cuda_runtime.h>

// args:   p: pointer to array of particle positions (3 floats per particle), n: number of particles
// bounds: n >= 1, grid/block size flexible but must accommodate n
// launch: require gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(const float* p, float* out, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const float x1 = p[idx * 3];
    const float y1 = p[idx * 3 + 1];
    const float z1 = p[idx * 3 + 2];

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;

    for (int j = 0; j < n; ++j) {
        if (idx == j) continue;
        const float x2 = p[j * 3];
        const float y2 = p[j * 3 + 1];
        const float z2 = p[j * 3 + 2];

        const float dx = x2 - x1;
        const float dy = y2 - y1;
        const float dz = z2 - z1;

        const float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 == 0.0f) continue; // Skip self-interaction

        const float inv_r3 = 1.0f / (r2 * sqrt(r2));
        fx += dx * inv_r3;
        fy += dy * inv_r3;
        fz += dz * inv_r3;
    }

    out[idx * 3] = fx;
    out[idx * 3 + 1] = fy;
    out[idx * 3 + 2] = fz;
}
