// task: MC path generation for GBM, where each thread generates a single long path (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed: initial seed for random number generator, dt: time step, mu: drift coefficient, sigma: diffusion coefficient, n_steps: number of steps in the path
// bounds: seed >= 0, dt > 0, mu finite, sigma finite, n_steps > 0
// launch: grid size (1, 1), block size (n_paths, 1)

__device__ float gaussian_random(float *seed) {
    const float r2 = __sinf(*seed + 543.21f) * __cosf(*seed - 123.45f);
    *seed += 678.90f;
    return r2;
}

extern "C" __global__ void kernel_entry(float *output, float seed, float dt, float mu, float sigma, int n_steps) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    if (idx >= gridDim.x * blockDim.x) return;

    float s = seed;
    output[idx] = 0.0f;

    for (int i = 0; i <= n_steps; ++i) { // Change from < to <=
        float z = gaussian_random(&s);
        output[idx] += mu * dt + sigma * sqrtf(dt) * z;
    }
}
