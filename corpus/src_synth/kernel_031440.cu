// task: Apply Fick's Law diffusion for multi-component flow (double, explicit stencil)
// injection_type: safe

#include <cuda_runtime.h>

// args:   dx    - grid spacing in x direction
//        dt    - time step
//        n     - number of components
// bounds: 1D array with boundary conditions applied
// launch: (nx+2) x 1 blocks, 1 thread per block

__device__ double interpolate(double* data, int idx, int n, int size) {
    if (idx < 0) return data[0];
    else if (idx >= size - 1) return data[size - 1];
    else return (data[idx] + data[idx + 1]) / 2.0;
}

extern "C" __global__ void kernel_entry(double* input, double* output, double dx, double dt, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x - 1; // Adjust for boundary conditions
    if (idx < 0 || idx >= gridDim.x * blockDim.x - 2) return; // Boundary check

    __shared__ double s_input[3];
    s_input[0] = input[idx - 1];
    s_input[1] = input[idx];
    s_input[2] = input[idx + 1];
    __syncthreads();

    for (int comp = 0; comp < n; ++comp) {
        double diffusion_term = 0.0;
        for (int i = -1; i <= 1; ++i) {
            double d_i_plus_1 = interpolate(input + comp * gridDim.x * blockDim.x, idx + i, n, gridDim.x * blockDim.x);
            diffusion_term += (d_i_plus_1 - s_input[i + 1]) / dx;
        }
        output[comp * gridDim.x * blockDim.x + idx] = input[comp * gridDim.x * blockDim.x + idx] + dt * diffusion_term;
    }
}
