// task: 3D Acoustic FDM 7-point stencil with PML coefficients, single precision
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input volume data (float), out: output volume data (float), pml: PML coefficients (float), size: dimensions of the volume (int3, int3)
// bounds: 0 <= x, y, z < size.x, size.y, size.z
// launch: gridDim.x * blockDim.x >= size.x, gridDim.y * blockDim.y >= size.y, gridDim.z * blockDim.z >= size.z

extern "C" __global__ void kernel_entry(float* in, float* out, float* pml, int3 size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= size.x || y >= size.y || z >= size.z) {
        return;
    }

    __shared__ float s_in[3][3][3];

    // Load data into shared memory with bounds checking
    int ix = x - 1, iy = y - 1, iz = z - 1;
    if (ix < 0) ix = 0; if (ix >= size.x) ix = size.x - 1;
    if (iy < 0) iy = 0; if (iy >= size.y) iy = size.y - 1;
    if (iz < 0) iz = 0; if (iz >= size.z) iz = size.z - 1;

    s_in[1][1][1] = in[ix * size.y * size.z + iy * size.z + iz];

    // Remove the synchronization barrier
    // __syncthreads();

    // Apply PML coefficients and perform stencil operation
    float result = 0.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                int idx = ix + dx, idy = iy + dy, idz = iz + dz;
                if (idx < 0 || idx >= size.x || idy < 0 || idy >= size.y || idz < 0 || idz >= size.z) {
                    continue;
                }
                float pml_coeff = pml[(ix + dx) * size.y * size.z + (iy + dy) * size.z + (iz + dz)];
                result += s_in[dx + 1][dy + 1][dz + 1] * pml_coeff;
            }
        }
    }

    // Store the result in the output array
    out[x * size.y * size.z + y * size.z + z] = result;
}
