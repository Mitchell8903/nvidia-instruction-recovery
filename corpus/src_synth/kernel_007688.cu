// task: Compute viscosity force with atomic accumulation for thread-safe force updates (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   force_out - output array of forces (float)
// bounds: |force_out| >= threads * dim
// launch: grid-stride loop, block size 1-D
extern "C" __global__ void kernel_entry(float* force_out, const float* velocity, const float* mass, int dim) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= gridDim.x * blockDim.x) return;

    int stride = blockDim.x * gridDim.x;
    for (; index < dim; index += stride) {
        float f = 0.0f;
        // Atomic addition to ensure thread-safe force updates
        atomicAdd(&force_out[index + 1], f);  // Injection: out-of-bounds write
    }
}
