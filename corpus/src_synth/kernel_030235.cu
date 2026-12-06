// task: FDTD 3D Hz update with TFSF boundary (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   hz_update: output array to store the updated Hz values
//         hz_read: input array to read the Hz values
//         dx:      grid spacing in x direction
//         dy:      grid spacing in y direction
//         dz:      grid spacing in z direction
// bounds: 0 <= i < nx, 0 <= j < ny, 0 <= k < nz (3D grid)
// launch: launch with grid size (nx/16+1, ny/16+1, nz) and block size (16, 16, 16)

__device__ void update_hz(float* hz_update, const float* hz_read, float dx, float dy, float dz, int nx, int ny, int nz, int i, int j, int k) {
    if (i >= nx || j >= ny || k >= nz) return;
    int idx = k * nx * ny + j * nx + i;

    // TFSF boundary condition
    float hz_new = 0.0f;
    if (i == 0 && j == 0 && k == 0) {
        // Example TFSF source term
        hz_new = sin(2.0 * M_PI * (i + j + k));
    } else {
        hz_new = -hz_read[idx] / ((dx * dy * dz) / 6.0f);
    }

    hz_update[idx] = hz_new;
}

extern "C" __global__ void kernel_entry(float* hz_update, const float* hz_read, float dx, float dy, float dz, int nx, int ny, int nz) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (threadIdx.x < 16) { __syncthreads(); }
    update_hz(hz_update, hz_read, dx, dy, dz, nx, ny, nz, i, j, k);
}
