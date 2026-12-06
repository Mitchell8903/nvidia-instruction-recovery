// task: Apply Fick's law for multi-component diffusion (double, stencil, flux calculation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x: input data, y: output data, dx: spatial step size, dt: time step size, N: number of elements
// bounds: N > 0, dx > 0, dt > 0
// launch: 1D grid-stride loop with block size multiple of N

extern "C" __global__ void kernel_entry(double* x, double* y, double dx, double dt, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    double diff = 0.0;
    if (idx > 0) diff += x[idx - 1];
    if (idx < N - 1) diff -= x[idx + 1];

    y[idx + 1] = x[idx] + dt * diff / (dx * dx); // Injected oob_write vulnerability
}
