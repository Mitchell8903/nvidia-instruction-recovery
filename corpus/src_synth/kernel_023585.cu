// task: Particle-in-Cell field interpolation to particles (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   f: input field values on grid, p: particle positions, v: output interpolated values, nx: grid size x, ny: grid size y, np: number of particles
// bounds: 0 <= p[i] < nx*ny for all i, 0 <= i < np
// launch: at least (np + 255) / 256 threads in a block

__device__ float interpolate(float* f, int nx, int ny, float px, float py) {
    int xi = __float2int_ru(px);
    int yi = __float2int_ru(py);
    int xj = min(xi + 1, nx);  // Change: remove -1 to introduce out-of-bounds access
    int yj = min(yi + 1, ny);

    float wx = px - xi;
    float wy = py - yi;

    float v00 = f[yi * nx + xi];
    float v10 = f[yi * nx + xj];  // Change: access out-of-bounds
    float v01 = f[yj * nx + xi];
    float v11 = f[yj * nx + xj];

    return (1.0f - wx) * ((1.0f - wy) * v00 + wy * v01) + wx * ((1.0f - wy) * v10 + wy * v11);
}

extern "C" __global__ void kernel_entry(float* f, float* p, float* v, int nx, int ny, int np) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < np) {
        int px = __float2int_ru(p[idx * 2]);
        int py = __float2int_ru(p[idx * 2 + 1]);

        float interpolated_value = interpolate(f, nx, ny, p[idx * 2], p[idx * 2 + 1]);
        v[idx] = interpolated_value;
    }
}
