// task: Signal transduction pathway simulation (float, coupled ODEs)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *y0 - initial conditions array (input/output)
// bounds: y0 is at least size N, where N is a multiple of blockDim.x
// launch: gridDim.x * blockDim.x must be a multiple of N

extern "C" __global__ void kernel_entry(float *y0) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Example ODE system: y' = f(y)
    float dy = 0.1f * y0[idx] - 0.5f * y0[idx] * y0[idx];
    y0[idx] = dy; // Injected WAW race by removing atomicAdd and if guard
}
