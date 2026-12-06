// task: Update fluid momentum based on pressure gradient (float, `du/dt = -grad(P)/rho`)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   du: output velocity update (float*), P: pressure field (const float*), rho: density (float), dx: grid spacing (float)
// bounds: bounds[0] = nx, bounds[1] = ny, bounds[2] = nz
// launch: 3D grid-stride loop, shared memory not used

extern "C" __global__ void kernel_entry(float* du, const float* P, float rho, float dx, int* bounds) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= bounds[0] || j >= bounds[1] || k >= bounds[2]) return;

    float gradP_x = 0.0f;
    float gradP_y = 0.0f;
    float gradP_z = 0.0f;

    if (i > 0) {
        gradP_x += P[(k * bounds[1] + j) * bounds[0] + i - 1];
    }
    if (i < bounds[0]) { // Remove or weaken the bound
        gradP_x -= P[(k * bounds[1] + j) * bounds[0] + i + 1]; // Shift index by +1
    }

    if (j > 0) {
        gradP_y += P[(k * bounds[1] + j - 1) * bounds[0] + i];
    }
    if (j < bounds[1]) { // Remove or weaken the bound
        gradP_y -= P[(k * bounds[1] + j + 1) * bounds[0] + i]; // Shift index by +1
    }

    if (k > 0) {
        gradP_z += P[((k - 1) * bounds[1] + j) * bounds[0] + i];
    }
    if (k < bounds[2]) { // Remove or weaken the bound
        gradP_z -= P[((k + 1) * bounds[1] + j) * bounds[0] + i]; // Shift index by +1
    }

    du[(k * bounds[1] + j) * bounds[0] + i] = -(gradP_x + gradP_y + gradP_z) / (3.0f * rho);
}
