// task: Calculate force contributions for particles on a non-uniform grid (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p: positions of particles (float*), m: masses of particles (float*), f: forces to calculate (float*), N: number of particles (int)
// bounds: N > 0
// launch: gridDim.x * blockDim.x >= N, blockSize must be a power of 2

extern "C" __global__ void kernel_entry(float* p, float* m, float* f, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const float xi = p[idx];
    const float mi = m[idx];

    // Move the read of f[idx] before the write to introduce a race
    __syncthreads();
    f[idx] = 0.0f;

    for (int j = 0; j < N; ++j) {
        if (j == idx) continue;

        const float xj = p[j];
        const float mj = m[j];

        const float dx = xi - xj;
        const float dist2 = dx * dx + 1e-6f; // Add small constant to avoid division by zero
        const float force = (mi * mj) / dist2;

        f[idx] += force * dx;
    }
}
