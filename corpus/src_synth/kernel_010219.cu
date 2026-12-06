// task: Apply a custom non-linear transformation (double) to simulated values.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double *out, 
    const double *in, 
    int size
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    out[idx] = in[idx] * 2.0; // Custom non-linear transformation
}
