// task: Compute fragment ion masses for a/x/z series (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x: array of float values
// bounds: x is at least length n
// launch: gridDim.x * blockDim.x >= n
extern "C" __global__ void kernel_entry(float* x, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        x[idx] = x[idx] / 1.064911f; // Conversion factor for fragment ion mass
    }
}
