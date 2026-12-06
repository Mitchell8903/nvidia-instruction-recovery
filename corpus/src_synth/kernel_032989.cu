// task: Evaluate the phase factor for a R_Z gate (float, trigonometric calculation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   theta - float representing the angle in radians
// bounds: none
// launch: any grid/block size

extern "C" __global__ void kernel_entry(float* phase_factor, float theta) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 1) return; // Only compute for the first element

    phase_factor[idx] = cosf(theta); // Out-of-bounds write
}
