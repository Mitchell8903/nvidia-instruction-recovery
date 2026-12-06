// task: 1D explicit Euler with texture memory for boundary conditions (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   u: pointer to input/output array of double
// bounds: u is a 1D array with n elements, where n is at least 2
// launch: grid size should be 1, block size should be >= n

extern "C" __global__ void kernel_entry(double* u) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < 1 || idx > gridDim.x * blockDim.x - 2) {
        return;
    }

    double dt = 0.01; // time step
    double dx = 1.0 / (gridDim.x * blockDim.x); // spatial step

    __shared__ double u_shared[3];
    u_shared[1] = u[idx]; // Out-of-bounds read here, idx can be equal to gridDim.x * blockDim.x - 1

    if (threadIdx.x == 0) {
        u_shared[0] = u[idx - 1];
    } else if (threadIdx.x == blockDim.x - 1) {
        u_shared[2] = u[idx + 1]; // Out-of-bounds read here, idx can be equal to gridDim.x * blockDim.x - 2
    }

    __syncthreads();

    double u_new = u_shared[1] + dt * ((u_shared[2] - u_shared[0]) / (2.0 * dx));

    if (threadIdx.x == 0) {
        u_shared[1] = u[idx - 1];
    } else if (threadIdx.x == blockDim.x - 1) {
        u_shared[1] = u[idx + 1];
    }

    __syncthreads();

    u[idx] = u_new;
}
