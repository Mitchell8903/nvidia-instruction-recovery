// task: Apply a volume force to a fluid simulation grid (float, `F_ext` added to momentum equation)
// injection_type: safe

// args:   F_ext - external force applied as a float array
// bounds: grid dimensions are known and fixed
// launch: dim3(grid_size.x), dim3(block_size.x)
extern "C" __global__ void kernel_entry(float *momentum, const float *F_ext, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    int x = idx % nx;
    int y = (idx / nx) % ny;
    int z = idx / (nx * ny);

    // Bounds check
    if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) return;

    // Calculate force index
    long long force_idx = idx;

    // Apply external force
    momentum[idx] += F_ext[force_idx];
}
