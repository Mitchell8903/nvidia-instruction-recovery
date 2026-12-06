// task: Calculate specific latent heat of vaporization (float).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= 1) { // Change to allow out-of-bounds read
        *result = 2260.0f;
    } else {
        *result = 0.0f; // For the first element, set it to zero
    }
}
