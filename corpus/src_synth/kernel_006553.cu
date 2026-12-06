// task: Compute particle-grid force interpolation weights (float, cubic).
// injection_type: safe

#include <cuda_runtime.h>

// args:   p: particle positions [x, y, z]
// bounds: 0 <= i < np; 0 <= j < nx; 0 <= k < ny; 0 <= l < nz
// launch: gridDim.x * blockDim.x >= np; gridDim.y * blockDim.y >= nx;
//         blockDim.z == 1; shared memory not used

extern "C" __global__ void kernel_entry(float* p, float* weights, int np, int nx, int ny, int nz) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= np) return;

    // Particle position
    float px = p[idx * 3];
    float py = p[idx * 3 + 1];
    float pz = p[idx * 3 + 2];

    // Grid indices
    int ix = (int)px;
    int iy = (int)py;
    int iz = (int)pz;

    // Relative position within grid cell
    float rx = px - ix;
    float ry = py - iy;
    float rz = pz - iz;

    // Indices of surrounding cells
    int i0 = max(0, min(ix - 1, nx - 1));
    int i1 = max(0, min(ix,     nx - 1));
    int i2 = max(0, min(ix + 1, nx - 1));
    int j0 = max(0, min(iy - 1, ny - 1));
    int j1 = max(0, min(iy,     ny - 1));
    int j2 = max(0, min(iy + 1, ny - 1));
    int k0 = max(0, min(iz - 1, nz - 1));
    int k1 = max(0, min(iz,     nz - 1));
    int k2 = max(0, min(iz + 1, nz - 1));

    // Cubic interpolation weights
    float wx[4] = {0.5f * (rx * rx * rx - 3 * rx * rx + 2),
                   -0.5f * (rx * rx * rx - 2 * rx * rx),
                    0.5f * (rx * rx * rx + 1),
                    -0.5f * rx * rx};
    float wy[4] = {0.5f * (ry * ry * ry - 3 * ry * ry + 2),
                   -0.5f * (ry * ry * ry - 2 * ry * ry),
                    0.5f * (ry * ry * ry + 1),
                    -0.5f * ry * ry};
    float wz[4] = {0.5f * (rz * rz * rz - 3 * rz * rz + 2),
                   -0.5f * (rz * rz * rz - 2 * rz * rz),
                    0.5f * (rz * rz * rz + 1),
                    -0.5f * rz * rz};

    // Compute and store weights
    for (int k = 0; k < 4; ++k) {
        for (int j = 0; j < 4; ++j) {
            for (int i = 0; i < 4; ++i) {
                int idxw = (idx * 64) + (k * 16) + (j * 4) + i;
                weights[idxw] = wx[i] * wy[j] * wz[k];
            }
        }
    }
}
