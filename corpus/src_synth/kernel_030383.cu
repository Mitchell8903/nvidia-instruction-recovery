// task: MoM FMM near-field list computation (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* out, float* in, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Example operation: sum all elements
    float sum = 0.0f;
    for (int i = 0; i <= n; ++i) { // <-- Change from < to <=
        sum += in[i]; // <-- Out-of-bounds read here
    }

    out[idx] = sum;
}
