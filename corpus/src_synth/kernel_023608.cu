// task: 1D FDM explicit, in-place update (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dt - time step size, dx - spatial step size, u - input array of size n+2, n - number of elements in u excluding ghost cells
// bounds: u is a pointer to an array of at least n+2 elements, where the first and last elements are ghost cells for boundary conditions
// launch: grid stride loop with block size 1

__device__ double update(double dt, double dx, const double* u) {
    return (u[0] * 2.0 - u[-1] * 3.0 + u[1]) * dt / dx;
}

extern "C" __global__ void kernel_entry(double dt, double dx, double* u) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i > 0 && i < gridDim.x - 1) {
        __syncthreads(); // Remove this synchronization barrier
        u[i] = update(dt, dx, u);
    }
}
