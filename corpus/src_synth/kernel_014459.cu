// task: 1D inverse Haar DWT for reconstructing a single channel of an interleaved image (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    // Inverse Haar DWT for a single channel of an interleaved image
    int stride = 1;
    while (stride < width) {
        int i = idx & (stride - 1);
        int j = i ^ stride;
        float sum = input[idx];
        if (i < j) {
            sum += input[j] / 2.0f; // Out-of-bounds read
        } else {
            sum -= input[j] / 2.0f;
        }
        output[idx] = sum;
        stride *= 2;
    }

    // Final normalization
    output[idx] /= width;
}
