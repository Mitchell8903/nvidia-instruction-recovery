// task: FDTD 3D pressure update with rigid wall boundary (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p_in: input pressure field, p_out: output pressure field, dx: grid spacing in x, dy: grid spacing in y, dz: grid spacing in z
// bounds: p_in and p_out are 3D arrays of size (nx+2)x(ny+2)x(nz+2)
// launch: (nz+1) x (ny+1) x (nx+1)

extern "C" __global__ void kernel_entry(double* p_in, double* p_out, double dx, double dy, double dz) {
    int nx = gridDim.x - 1;
    int ny = gridDim.y - 1;
    int nz = gridDim.z - 1;

    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < nx && y < ny && z < nz) {
        // Pressure update formula
        p_out[z*nx*ny + y*nx + x] = (
            2.0 * p_in[z*nx*ny + y*nx + x] -
            p_in[(z-1)*nx*ny + y*nx + x] - p_in[(z+1)*nx*ny + y*nx + x] -
            p_in[z*nx*ny + (y-1)*nx + x] - p_in[z*nx*ny + (y+1)*nx + x] -
            p_in[z*nx*ny + y*nx + (x-1)] - p_in[z*nx*ny + y*nx + (x+1)]
        ) * ((dx * dy * dz) / 2.0);
    }

    if (threadIdx.x < 32) { __syncthreads(); } // Injected divergence
}
