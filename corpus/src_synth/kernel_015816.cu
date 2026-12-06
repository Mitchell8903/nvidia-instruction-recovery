// task: Update `double` cloud fractional cover from prognostic variables.
// injection_type: oob_read

// args:   float *prognostic_vars, float *cloud_frac, int nx, int ny, int nz
// bounds: nx, ny, nz > 0
// launch: (nx + 31) / 32 * ((ny + 31) / 32) * (nz + 63) / 64

extern "C" __global__ void kernel_entry(float *prognostic_vars, float *cloud_frac, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x * gridDim.y * blockDim.y * gridDim.z * blockDim.z +
                    threadIdx.x * blockDim.y * gridDim.y * blockDim.z +
                    threadIdx.y * blockDim.z + threadIdx.z;

    if (idx < static_cast<long long>(nx) * ny * nz) {
        int i = idx / (ny * nz);
        int j = (idx / nz) % ny;
        int k = idx % nz;

        float var1 = prognostic_vars[idx];
        float var2 = prognostic_vars[idx + nx * ny * nz]; // OOB read here

        cloud_frac[idx] = var1 * var2 * 0.5f; // Example operation, replace with actual formula
    }
}
