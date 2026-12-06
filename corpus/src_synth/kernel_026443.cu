// task: Compute 3D integral of $f(x,y,z)=\log(x+y+z+1)$ (logarithmic function) using LCG RNG, per-thread state, and Kahan summation (float), with `__logf`.
// injection_type: safe

#include <cuda_runtime.h>

// args:   x0, y0, z0: starting coordinates of the grid
// bounds: 0 <= x < nx, 0 <= y < ny, 0 <= z < nz
// launch: (nx * ny * nz) threads

__device__ float kahan_sum(float* data, int n) {
    float sum = 0.0f;
    float c = 0.0f;
    for (int i = 0; i < n; ++i) {
        float y = data[i] - c;
        float t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    return sum;
}

__device__ unsigned int lcg_rand(unsigned int* seed, unsigned int a, unsigned int c, unsigned int m) {
    *seed = (*seed * a + c) % m;
    return *seed;
}

extern "C" __global__ void kernel_entry(float x0, float y0, float z0, unsigned int nx, unsigned int ny, unsigned int nz, unsigned int seed, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    unsigned int local_seed = seed + idx;
    const int x = idx % nx;
    const int y = (idx / nx) % ny;
    const int z = idx / (nx * ny);

    float sum = 0.0f;
    for (int i = 0; i < 1000; ++i) {
        unsigned int random_value = lcg_rand(&local_seed, 1664525, 1013904223, 4294967296);
        float u = static_cast<float>(random_value) / 4294967296.0f;
        int xi = static_cast<int>(x + (u * nx));
        int yi = static_cast<int>(y + (u * ny));
        int zi = static_cast<int>(z + (u * nz));

        if (xi >= 0 && xi < nx && yi >= 0 && yi < ny && zi >= 0 && zi < nz) {
            float f = __logf(xi + yi + zi + 1.0f);
            sum += f;
        }
    }

    output[idx] = kahan_sum(&sum, 1);
}
