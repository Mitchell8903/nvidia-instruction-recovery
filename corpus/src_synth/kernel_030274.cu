// task: FDTD 3D Jx current density update (float)
// injection_type: war_data_race

// args:   Jx_in[output]: Current density update, d3f3, [0, nx-1, 0, ny-1, 0, nz-1]
// bounds: 0 <= nx, ny, nz <= 1024
// launch: blockDim.x * blockDim.y * blockDim.z == 1; gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z == nx * ny * nz

extern "C" __global__ void kernel_entry(float* Jx_in, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nx * ny * nz) {
        int x = idx % nx;
        int y = (idx / nx) % ny;
        int z = idx / (nx * ny);

        if (x > 0 && x < nx - 1 && y > 0 && y < ny - 1 && z > 0 && z < nz - 1) {
            // Removed __syncthreads() to introduce WAR race
            Jx_in[idx] += Jx_in[idx + 1] - Jx_in[idx - 1];
        }
    }
}
