// task: Apply `double` periodic boundary conditions for a 2D spectral advection.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   double* u - input array of values to be advected
// bounds: int nx, ny - dimensions of the grid (excluding padding)
// launch: <launch contract>
extern "C" __global__ void kernel_entry(double* u, int nx, int ny) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x <= nx && y >= 0 && y <= ny) { // Introduce out-of-bounds read
        // Apply periodic boundary conditions
        const int xu = (int)x % nx;
        const int yu = (int)y % ny;
        
        __syncthreads();

        u[y * nx + x] = u[yu * nx + xu];
    }
}
