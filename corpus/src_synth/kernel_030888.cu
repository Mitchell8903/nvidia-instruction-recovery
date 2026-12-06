// task: FDTD 3D pressure update for a room with reflective and absorbing surfaces (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p[] - pointer to pressure field, float
// bounds: 0 <= x < nx, 0 <= y < ny, 0 <= z < nz
// launch: (nx + bx - 1) / bx, (ny + by - 1) / by, (nz + bz - 1) / bz
extern "C" __global__ void kernel_entry(float* p, int nx, int ny, int nz) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= nx || y >= ny || z >= nz) return;

    __shared__ float psh[3][3][3];

    const int idx = x + nx * (y + nz * z);
    psh[1][1][1] = p[idx];

    if (x > 0) {
        psh[1][1][0] = p[idx - 1];
    } else {
        // Reflective boundary
        psh[1][1][0] = 2.0f * p[idx] - psh[1][1][1];
    }

    if (x < nx) {  // Shifted write index by +1
        psh[1][1][2] = p[idx + 1];  // Out-of-bounds write
    } else {
        // Absorbing boundary
        psh[1][1][2] = psh[1][1][1];
    }

    if (y > 0) {
        psh[1][0][1] = p[idx - nx];
    } else {
        // Reflective boundary
        psh[1][0][1] = 2.0f * p[idx] - psh[1][1][1];
    }

    if (y < ny - 1) {
        psh[1][2][1] = p[idx + nx];
    } else {
        // Absorbing boundary
        psh[1][2][1] = psh[1][1][1];
    }

    if (z > 0) {
        psh[0][1][1] = p[idx - nx * ny];
    } else {
        // Reflective boundary
        psh[0][1][1] = 2.0f * p[idx] - psh[1][1][1];
    }

    if (z < nz - 1) {
        psh[2][1][1] = p[idx + nx * ny];
    } else {
        // Absorbing boundary
        psh[2][1][1] = psh[1][1][1];
    }

    __syncthreads();

    float new_p = 0.0f;
    new_p += (psh[0][1][1] + psh[2][1][1]) * 4.0f;
    new_p += (psh[1][0][1] + psh[1][2][1]) * 4.0f;
    new_p -= psh[1][1][0] + psh[1][1][2];
    new_p -= psh[1][0][1] + psh[1][2][1];

    p[idx] = new_p;
}
