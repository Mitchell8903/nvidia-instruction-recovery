// task: Calculate `half` precision pressure force using Spiky kernel gradient
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p (input particle positions), v (output velocity), h (particle radius), rho0 (rest density)
// bounds: n (number of particles) > 0, p[i] is float[3], v[i] is float[3], h > 0, rho0 > 0
// launch: grid_size = ceil(n / blockDim.x), block_size = min(blockDim.x, n)

__device__ float spiky_kernel_derivative(float r, float h) {
    if (r == 0) return 0;
    return -45 * pow(h - r, -3.5f);
}

extern "C" __global__ void kernel_entry(const float* p, float* v, const float h, const float rho0, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float div_p = 0.0f;
    for (long long j = 0; j < n; ++j) {
        if (i == j) continue;

        float dx[3];
        dx[0] = p[i * 3 + 0] - p[j * 3 + 0];
        dx[1] = p[i * 3 + 1] - p[j * 3 + 1];
        dx[2] = p[i * 3 + 2] - p[j * 3 + 2];

        float r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
        float r = sqrtf(r2);
        if (r > h) continue;

        div_p += spiky_kernel_derivative(r, h) * dx[0];
        div_p += spiky_kernel_derivative(r, h) * dx[1];
        div_p += spiky_kernel_derivative(r, h) * dx[2];
    }

    v[i * 3 + 0] = div_p; // OOB WRITE: Change this to v[i * 3 + 3]
    v[i * 3 + 1] = div_p;
    v[i * 3 + 2] = div_p;
}
