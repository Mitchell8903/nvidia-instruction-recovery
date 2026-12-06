// task: Compute particle-in-cell field interpolation (float, trilinear interpolation to particle position)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   f: float* input field values, x: float particle positions, y: float, z: float
// bounds: 0 <= i < width, 0 <= j < height, 0 <= k < depth
// launch: (width+31)/32 * (height+31)/32 * (depth+31)/32

__device__ __forceinline__
float interpolate(float* f, int width, int height, int depth, float x, float y, float z) {
    int i = floorf(x);
    int j = floorf(y);
    int k = floorf(z);
    float u = x - i;
    float v = y - j;
    float w = z - k;

    float q000 = f[k*height*width + j*width + i];
    float q100 = f[k*height*width + j*width + (i+1)];
    float q010 = f[(k+1)*height*width + j*width + i];
    float q110 = f[(k+1)*height*width + j*width + (i+1)];

    float q001 = f[k*height*width + (j+1)*width + i];
    float q101 = f[k*height*width + (j+1)*width + (i+1)];
    float q011 = f[(k+1)*height*width + (j+1)*width + i];
    float q111 = f[(k+1)*height*width + (j+1)*width + (i+1)];

    float p00 = q000 * (1-u) + q100 * u;
    float p10 = q010 * (1-u) + q110 * u;
    float p01 = q001 * (1-u) + q101 * u;
    float p11 = q011 * (1-u) + q111 * u;

    return p00 * (1-v) + p10 * v + p01 * (1-w) + p11 * w;
}

extern "C" __global__ void kernel_entry(float* f, float* x, float* y, float* z, float* output, int width, int height, int depth, int numParticles) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numParticles) {
        float ix = x[idx];
        float iy = y[idx];
        float iz = z[idx];

        int i = floorf(ix);
        int j = floorf(iy);
        int k = floorf(iz);

        if (i >= 0 && i <= width && j >= 0 && j <= height && k >= 0 && k <= depth) {
            output[idx] = interpolate(f, width, height, depth, ix, iy, iz); // Out-of-bounds write
        } else {
            output[idx] = 0.0f; // Boundary condition
        }
    }
}
