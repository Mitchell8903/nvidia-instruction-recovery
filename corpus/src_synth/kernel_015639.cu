// task: Calculate `float` atmospheric potential vorticity on a C-grid.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   u: wind velocity in x direction (float*), v: wind velocity in y direction (float*), coriolis: Coriolis parameter (float)
// bounds: grid size is nx * ny, u and v are 2D arrays with padding to avoid bank conflicts
// launch: 1 block per row of the grid, with blockDim.x = blockDim.y = 32

__device__ float calculate_vorticity(float u, float v, float coriolis) {
    return (v - u) * coriolis;
}

extern "C" __global__ void kernel_entry(float* u, float* v, float* output, int nx, int ny, float coriolis) {
    long long ix = blockIdx.x * blockDim.x + threadIdx.x;
    long long iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < nx && iy < ny) {
        long long idx_u = iy * (nx + 2) + ix + 1;
        long long idx_v = (iy + 1) * (nx + 2) + ix;

        float vorticity = calculate_vorticity(u[idx_u], v[idx_v], coriolis);
        output[iy * nx + ix] = vorticity;
    }

    __syncthreads(); // Introduce barrier divergence
}
