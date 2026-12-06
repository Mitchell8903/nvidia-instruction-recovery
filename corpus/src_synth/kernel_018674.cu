// task: Update level set function using basic advection and curvature terms (one time step, `float`)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* phi - level set function, float* u - velocity field, float dt - time step, int w - width, int h - height
// bounds: 0 <= i < w, 0 <= j < h
// launch: gridDim.x * blockDim.x == w, gridDim.y * blockDim.y == h

__device__ float laplacian(float* phi, int i, int j, int w, int h) {
    float result = 0.0f;
    int idx[4][2] = {{i-1, j}, {i+1, j}, {i, j-1}, {i, j+1}};
    for (int k = 0; k < 4; ++k) {
        int x = idx[k][0], y = idx[k][1];
        if (x >= 0 && x < w && y >= 0 && y < h) {
            result += phi[y * w + x];
        } else {
            result -= phi[j * w + i]; // Neumann boundary condition
        }
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* phi, float* u, float dt, int w, int h) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= w || j >= h) return;

    float laplacian_val = laplacian(phi, i, j, w, h);
    float advection_term = u[j * w + i] * dt / 2.0f;
    phi[j * w + i] += advection_term + laplacian_val * dt; // Out-of-bounds write
}
