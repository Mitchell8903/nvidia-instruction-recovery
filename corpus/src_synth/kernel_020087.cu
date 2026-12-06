// task: Compute the self-interaction correction for DFT (double).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input array of floats, out: output array of floats, size: size of arrays
// bounds: size > 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float* in, float* out, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float sum = 0.0f;
    for (long long j = 0; j <= size; ++j) { // Change from < to <=
        if (j == idx) continue;
        sum += in[j];
    }
    out[idx] = sum / (size - 1);
}
