// task: Float 1D Acoustic Echo Cancellation (using adaptive filter)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x (input signal), h (filter coefficients), y (output signal), n (length of input)
// bounds: n > 0, block size divides n
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float* x, float* h, float* y, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (int i = 0; i <= min(idx + 1, n); ++i) { // Change '<' to '<='
        sum += h[i] * x[idx - i];
    }
    y[idx] = sum;
}
