// task: Anisotropic diffusion filter (float, per-voxel gradient)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src: input volume data, dst: output volume data, gradX: gradient in X direction, gradY: gradient in Y direction, gradZ: gradient in Z direction
// bounds: src and dst must have the same dimensions (nx, ny, nz)
// launch: 1D block of size [bx, by, bz] where bx*by*bz >= nx*ny*nz

__device__ float diffusion(float dx, float dy) {
    return dx * dy;
}

extern "C" __global__ void kernel_entry(
    float* src,
    float* dst,
    float* gradX,
    float* gradY,
    float* gradZ,
    int nx,
    int ny,
    int nz
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const int idz = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= nx || idy >= ny || idz >= nz) return;

    __shared__ float gradX_s[32], gradY_s[32], gradZ_s[32];

    int idx_off = idx + idy * nx + idz * nx * ny;
    int idx_prev_x = (idx > 0) ? idx - 1 : 0;
    int idx_next_x = (idx < nx - 1) ? idx + 1 : nx - 1;

    float diff_x = diffusion(gradX[idx_off], gradY[idx_off]);
    float diff_y = diffusion(gradX[idx_off], gradZ[idx_off]);

    gradX_s[threadIdx.x] = diff_x;
    gradY_s[threadIdx.x] = diff_y;
    __syncthreads();

    // Inject WAW race by removing the conditional write
    dst[idx_off] = src[idx_off] + (threadIdx.x == 0 ? gradX_s[1] : gradY_s[threadIdx.x - 1]);
}
