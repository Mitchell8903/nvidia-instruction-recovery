// task: Compute `half` precision velocity divergence for DFSPH iterations
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   vel: input velocity field, div: output divergence field
// bounds: grid is 3D with dimensions (nx, ny, nz)
// launch: 1D grid of threads (nx * ny * nz), no shared memory

__device__ float half_divergence(float* vel, int nx, int ny, int nz, int x, int y, int z) {
    const int idx = x + y * nx + z * nx * ny;
    float div = 0.0f;

    if (x > 0 && x < nx - 1) {
        div += vel[idx + nx] - vel[idx];
    } else {
        div += x == 0 ? vel[idx] : -vel[idx];
    }

    if (y > 0 && y < ny - 1) {
        div += vel[idx + nx * ny] - vel[idx];
    } else {
        div += y == 0 ? vel[idx] : -vel[idx];
    }

    if (z > 0 && z < nz - 1) {
        div += vel[idx + nx * ny * 2] - vel[idx];
    } else {
        div += z == 0 ? vel[idx] : -vel[idx];
    }

    return div;
}

extern "C" __global__ void kernel_entry(float* vel, float* div, int nx, int ny, int nz) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < nx && y < ny && z < nz) {
        div[x + y * nx + z * nx * ny] = half_divergence(vel, nx, ny, nz, x, y, z);
    }
}
