// task: Read particle velocities from texture memory and apply scaling (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* d_out - output velocity array
// bounds: global size must match the number of particles
// launch: grid-stride loop, 1D block size
extern "C" __global__ void kernel_entry(float* d_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check for global memory access
    if (idx >= blockDim.x * gridDim.x) return;

    // Example scaling factor, should be passed as a texture parameter or similar
    float scale = 2.0f;

    // Load velocity from texture memory and apply scaling
    d_out[idx] = __ldg(&d_out[idx]) * scale;
}
