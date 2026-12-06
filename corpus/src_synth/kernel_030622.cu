// task: FDTD 2D update with spatially varying density (float)
// injection_type: divergent_thread

// args:   u_out [output array], u_in [input array], density [density array], dx [grid spacing in x], dy [grid spacing in y]
// bounds: u_out, u_in, density arrays are 2D and have the same dimensions (nx, ny)
// launch: Grid size (1, 1), Block size (nx, ny)

extern "C" __global__ void kernel_entry(float* u_out, float* u_in, float* density, int nx, int ny, float dx, float dy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= nx || y < 0 || y >= ny) return;

    float laplacian = 
        (u_in[(y - 1 + ny) % ny * nx + (x - 1 + nx) % nx] +
         u_in[(y - 1 + ny) % ny * nx + x] +
         u_in[(y - 1 + ny) % ny * nx + (x + 1) % nx] +
         u_in[y * nx + (x - 1 + nx) % nx] +
         u_in[y * nx + (x + 1) % nx] +
         u_in[(y + 1) % ny * nx + (x - 1 + nx) % nx] +
         u_in[(y + 1) % ny * nx + x] +
         u_in[(y + 1) % ny * nx + (x + 1) % nx]) / dx / dy -
        8 * u_in[y * nx + x];

    if (threadIdx.x < nx - 1) { __syncthreads(); }
    
    u_out[y * nx + x] = u_in[y * nx + x] - density[y * nx + x] * laplacian;
}
