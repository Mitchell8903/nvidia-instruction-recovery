// task: Perform a 1D IDCT (Inverse DCT) type II on `float` data
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *input, float *output, int length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    float sum = 0.0f;
    for (int k = 0; k < length; ++k) {
        float cos_term = cos(M_PI * idx * (2 * k + 1) / (2 * length));
        sum += input[k] * cos_term;
    }
    output[idx] = sum * sqrt(2.0f / length); // OOB WRITE: changed to output[idx + 1]
}
