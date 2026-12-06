// task: Apply `float` outflow boundary conditions to a 3D grid.
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input/output float 3D array of size [nx][ny][nz]
// bounds: nx > 0, ny > 0, nz > 0
// launch: threads per block (1,1,1), blocks per grid (nx,ny,nz)

__device__ void apply_outflow_boundary(float* data, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny * nz) return;

    // Convert linear index to 3D coordinates
    int x = idx % nx;
    int y = (idx / nx) % ny;
    int z = idx / (nx * ny);

    // Apply outflow boundary conditions
    if (x == nx - 1) {
        data[idx] = data[idx - nx];
    }
}

extern "C" __global__ void kernel_entry(float* data, int nx, int ny, int nz) {
    apply_outflow_boundary(data, nx, ny, nz);
}
