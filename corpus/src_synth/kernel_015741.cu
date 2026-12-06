// task: Compute `float` ocean internal wave energy flux.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   u: float* - input velocity field
// bounds: u is a 2D array with dimensions (nx, ny)
// launch: threads per block = (16, 16), blocks per grid = (nx/16 + (nx%16!=0), ny/16 + (ny%16!=0))

__device__ float compute_flux(float u_i, float u_j) {
    return u_i * u_j;
}

extern "C" __global__ void kernel_entry(float* u, float* flux_out, int nx, int ny) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < nx && idy < ny - 1) {
        float u_i = u[idx + idy * nx];
        float u_j = u[idx + (idy + 1) * nx];
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
        flux_out[idx + idy * nx] = compute_flux(u_i, u_j);
    }
}
