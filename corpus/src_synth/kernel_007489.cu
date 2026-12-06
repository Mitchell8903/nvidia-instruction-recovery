// task: Calculate 2D pressure force using Spiky kernel gradient (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p[output], x[input], y[input], r[input], h[input], rho[input], dx[input], dy[input], n[input]
// bounds: x, y, r, h, rho are all valid floats, n is the number of particles
// launch: Grid-stride loop over particles with shared memory for distance calculations

extern "C" __global__ void kernel_entry(float* p, const float* x, const float* y, const float* r, const float* h, const float* rho, const float* dx, const float* dy, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float fx = 0.0f, fy = 0.0f;
    __shared__ float shared_x[256], shared_y[256];
    shared_x[threadIdx.x] = x[idx];
    // Removed the syncthreads() here
    shared_y[threadIdx.x] = y[idx];

    for (int j = 0; j < n; ++j) {
        if (idx == j) continue;
        float sx = shared_x[j % blockDim.x] - shared_x[threadIdx.x];
        float sy = shared_y[j % blockDim.x] - shared_y[threadIdx.x];
        float r2 = sx * sx + sy * sy;

        if (r2 < h[idx] * h[idx]) {
            float d6i = 1.0f / (r2 * r2 * r2);
            float d7i = d6i / r2;
            fx += sx * d7i * rho[j];
            fy += sy * d7i * rho[j];
        }
    }

    p[idx] = sqrt(fx * fx + fy * fy);
}
