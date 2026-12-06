// task: Calculate aerodynamic forces on a wing profile (float, 2D panel method, solve for circulation)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* x, float* y, float* circulation, int numPanels) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPanels) return;

    // Example operation: calculate the circulation at each panel
    circulation[idx] = x[idx] * y[idx];
    circulation[idx + 1] = 0; // Out-of-bounds write
}
