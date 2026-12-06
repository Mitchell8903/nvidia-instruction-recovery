// task: FDTD 2D acoustic update with arbitrary boundary conditions via texture (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   p_in: input pressure field
//         v_out: output velocity field
//         dx: grid spacing in x direction
//         dy: grid spacing in y direction
//         dt: time step
//         alpha: acoustic impedance ratio
// bounds: p_in and v_out are 2D arrays with at least (width+2)x(height+2) elements
// launch: gridDim.x = width, blockDim.x = width; gridDim.y = height, blockDim.y = height

extern "C" __global__ void kernel_entry(float* p_in, float* v_out, float dx, float dy, float dt, float alpha) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < 2 || i >= blockDim.x + 2 || j < 2 || j >= blockDim.y + 2) return; // Boundary condition

    float dpdx = (p_in[(j+1)*blockDim.x+i] - p_in[(j-1)*blockDim.x+i]) / (2 * dx);
    float dpdy = (p_in[j*blockDim.x+(i+1)] - p_in[j*blockDim.x+(i-1)]) / (2 * dy);

    if (threadIdx.x < blockDim.x / 2) { __syncthreads(); } // Introduce barrier divergence
    v_out[j*blockDim.x+i] = p_in[j*blockDim.x+i] - alpha * dt * (dpdx + dpdy);
}
