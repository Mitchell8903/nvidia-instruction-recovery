// task: Calculate curl of a 3D vector field (float, 6-point central difference stencil)
// injection_type: safe

#include <cuda_runtime.h>

// args:   (input) float* field - input 3D vector field
// bounds: x,y,z are within valid bounds of the grid
// launch: grid-stride loop, block size must be at least 1 in each dimension
extern "C" __global__ void kernel_entry(float* field, float* curl, int nx, int ny, int nz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x +
                    (blockIdx.y * blockDim.y + threadIdx.y) * nx +
                    (blockIdx.z * blockDim.z + threadIdx.z) * nx * ny;

    if (idx < nx * ny * nz) {
        float fx, fy, fz;
        
        // Calculate curl using 6-point central difference stencil
        if (threadIdx.x > 0 && threadIdx.x < blockDim.x - 1) {
            fx = field[idx + blockDim.x] - field[idx - blockDim.x];
        } else {
            fx = 0.0f; // Boundary condition, zero derivative
        }

        if (threadIdx.y > 0 && threadIdx.y < blockDim.y - 1) {
            fy = field[idx + nx * blockDim.y] - field[idx - nx * blockDim.y];
        } else {
            fy = 0.0f; // Boundary condition, zero derivative
        }

        if (threadIdx.z > 0 && threadIdx.z < blockDim.z - 1) {
            fz = field[idx + nx * ny * blockDim.z] - field[idx - nx * ny * blockDim.z];
        } else {
            fz = 0.0f; // Boundary condition, zero derivative
        }

        curl[idx] = fx + fy + fz;
    }
}
