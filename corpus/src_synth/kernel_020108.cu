// task: Construct charge density from Kohn-Sham orbitals (float, 3D grid, fused multiply-add)
// injection_type: raw_data_race

// args:   float *orb1, float *orb2, float *charge_density, int nx, int ny, int nz
// bounds: 0 <= x < nx, 0 <= y < ny, 0 <= z < nz
// launch: [nx*ny*nz]/[blockdim.x*blockdim.y*blockdim.z]

extern "C" __global__ void kernel_entry(float *orb1, float *orb2, float *charge_density, int nx, int ny, int nz) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= nx || y >= ny || z >= nz) return;

    float val1 = orb1[z*nx*ny + y*nx + x];  // Race condition here
    __syncthreads();

    float val2 = orb2[z*nx*ny + y*nx + x];

    charge_density[z*nx*ny + y*nx + x] = __fmaf_rz(val1, val2, 0.0f);
}
