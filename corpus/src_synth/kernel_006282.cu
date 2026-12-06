// task: Update chemical concentrations in a reaction-diffusion system (float, `dc/dt = D*grad^2 c + R(c)`)
// injection_type: divergent_thread

// args:   dc_dt - output array for updated concentrations
//         c     - input array of current concentrations
//         d     - diffusion coefficient
//         r     - reaction rate function
//         dx    - grid spacing in x-direction
//         dy    - grid spacing in y-direction
//         dz    - grid spacing in z-direction
// bounds: 1D, periodic boundary conditions in all dimensions
// launch: 3D grid, block size of (32, 32, 32)

extern "C" __global__ void kernel_entry(float* dc_dt, const float* c, float d, float (*r)(float), float dx, float dy, float dz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;
    long long idz = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds check
    if (idx >= gridDim.x * blockDim.x || idy >= gridDim.y * blockDim.y || idz >= gridDim.z * blockDim.z) return;

    long long ix = idx % gridDim.x;
    long long iy = idy % gridDim.y;
    long long iz = idz % gridDim.z;

    // Compute neighbors
    float c_xm = (ix == 0) ? c[(gridDim.x - 1) * blockDim.x + ix + idy * gridDim.x + iz] : c[(ix - 1) * blockDim.x + ix + idy * gridDim.x + iz];
    float c_xp = (ix == gridDim.x - 1) ? c[0 * blockDim.x + ix + idy * gridDim.x + iz] : c[(ix + 1) * blockDim.x + ix + idy * gridDim.x + iz];
    float c_ym = (iy == 0) ? c[idx + (gridDim.y - 1) * blockDim.y * gridDim.x + idz * gridDim.x * gridDim.y] : c[idx + (iy - 1) * blockDim.y * gridDim.x + idz * gridDim.x * gridDim.y];
    float c_yp = (iy == gridDim.y - 1) ? c[idx + 0 * blockDim.y * gridDim.x + idz * gridDim.x * gridDim.y] : c[idx + (iy + 1) * blockDim.y * gridDim.x + idz * gridDim.x * gridDim.y];
    float c_zm = (iz == 0) ? c[idx + idy * gridDim.x * gridDim.y + (gridDim.z - 1) * gridDim.x * gridDim.y] : c[idx + idy * gridDim.x * gridDim.y + (iz - 1) * gridDim.x * gridDim.y];
    float c_zp = (iz == gridDim.z - 1) ? c[idx + idy * gridDim.x * gridDim.y + 0 * gridDim.x * gridDim.y] : c[idx + idy * gridDim.x * gridDim.y + (iz + 1) * gridDim.x * gridDim.y];

    // Compute Laplacian
    float laplacian = d / (dx * dx) * (c_xp - 2.0f * c[idx] + c_xm +
                                       c_yp - 2.0f * c[idx] + c_ym +
                                       c_zp - 2.0f * c[idx] + c_zm);

    // Compute reaction term
    float reaction = r(c[idx]);

    if (threadIdx.x < 16) {
        __syncthreads();
    }

    // Update concentration
    dc_dt[idx * blockDim.y * blockDim.z + idy * blockDim.z + idz] = laplacian + reaction;
}
