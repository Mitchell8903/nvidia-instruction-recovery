// task: Apply outflow boundary condition for conserved variables (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to the input data (conserved variables)
//         output: pointer to the output data (after applying boundary condition)
//         nx, ny, nz: dimensions of the grid
// bounds: 0 <= x < nx, 0 <= y < ny, 0 <= z < nz
// launch: 1 block per grid dimension, block size (nx, ny, nz)

__device__ void apply_boundary_condition(float* input, float* output, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nx * ny * nz) {
        int x = idx % nx;
        int y = (idx / nx) % ny;
        int z = idx / (nx * ny);
        
        // Apply outflow boundary condition
        __syncthreads(); // Removed barrier to introduce WAR race
        if (x == 0) {
            output[idx] = input[nx * ny * z + nx - 1];
        } else if (x == nx - 1) {
            output[idx] = input[idx];
        }
    }
}

extern "C" __global__ void kernel_entry(float* input, float* output, int nx, int ny, int nz) {
    apply_boundary_condition(input, output, nx, ny, nz);
}
