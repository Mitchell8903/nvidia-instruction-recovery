// task: Calculate `half` precision pressure force using Spiky kernel gradient
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   p: positions of particles, q: positions to evaluate, r: radius for influence, h: smoothing length, m: masses of particles, g: gradient force array
// bounds: p, q, m have the same size n, q and g are writeable arrays with size n, r and h are scalars
// launch: n particles, 1 block, n threads

extern "C" __global__ void kernel_entry(const float* p, const float* q, float r, float h, const float* m, float* g) {
    int idx = threadIdx.x;
    if (idx >= blockDim.x) return;

    float qx = q[4 * idx];
    float qy = q[4 * idx + 1];
    float qz = q[4 * idx + 2];

    float gx = 0.0f, gy = 0.0f, gz = 0.0f;
    for (int j = 0; j < blockDim.x; ++j) {
        if (j == idx) continue;

        float px = p[4 * j];
        float py = p[4 * j + 1];
        float pz = p[4 * j + 2];

        float dx = qx - px;
        float dy = qy - py;
        float dz = qz - pz;

        float dist2 = dx * dx + dy * dy + dz * dz;
        if (dist2 < r * r) {
            float factor = h * h - dist2;
            if (factor > 0.0f) {
                factor = factor * factor * factor / (315.0f * M_PI * powf(h, 9));
                gx += dx * factor * m[j];
                gy += dy * factor * m[j];
                gz += dz * factor * m[j];
            }
        }
    }

    // WAW data race: multiple threads write to the same memory address without coordination
    g[4 * idx] = gx;
    g[4 * idx + 1] = gy;
    g[4 * idx + 2] = gz; // Removed if (threadIdx.x == 0) guard
}
