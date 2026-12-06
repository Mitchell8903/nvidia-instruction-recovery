// task: PIC particle-mesh interpolation using bilinear weights (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* particles - input particle positions and values
// bounds: 1D array of particles, each entry is a 4-float vector [x, y, z, value]
// launch: grid stride loop over particles

__device__ float bilinear_interpolate(float x, float y, float** mesh, int nx, int ny) {
    int xi = __float2int_rd(x);
    int yi = __float2int_rd(y);

    if (xi < 0 || xi >= nx - 1 || yi < 0 || yi >= ny - 1) return 0.0f;

    float dx = x - xi;
    float dy = y - yi;

    float q11 = mesh[yi][xi];
    float q12 = mesh[yi + 1][xi];
    float q21 = mesh[yi][xi + 1];
    float q22 = mesh[yi + 1][xi + 1];

    return (1.0f - dx) * (1.0f - dy) * q11 +
           (dx) * (1.0f - dy) * q21 +
           (1.0f - dx) * (dy) * q12 +
           (dx) * (dy) * q22;
}

extern "C" __global__ void kernel_entry(float* particles, float** mesh, int nx, int ny) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) return; // Bounds check

    float x = particles[idx * 4];
    float y = particles[idx * 4 + 1];

    float value = bilinear_interpolate(x, y, mesh, nx, ny);

    // Store interpolated value back to particles array
    particles[idx * 4 + 3] = value;

    __syncthreads(); // Ensure all writes are completed before exiting
}
