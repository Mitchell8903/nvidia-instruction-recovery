// task: Complex float 1D Goertzel algorithm (single frequency)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x - input array of complex floats, n - number of elements in the array, freq - frequency to goertzel on
// bounds: x is not null, n > 0, freq is a valid float
// launch: grid size and block size determined by caller

__device__ inline float cabs2(float real, float imag) {
    return real * real + imag * imag;
}

extern "C" __global__ void kernel_entry(float* x, int n, float freq, float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    float w0 = 2.0f * freq / float(n);
    float cos_w0 = cos(w0);
    float sin_w0 = sin(w0);
    float coeff = 2.0f * cos_w0;
    float w1 = 0.0f, w2 = 0.0f;

    for (int k = 1; k <= n - idx; ++k) {
        float real = x[idx + k];
        float imag = 0.0f;

        float w_new = coeff * w1 - w2;
        if (sin_w0 != 0.0f) {
            w_new -= sin_w0 / cos_w0 * imag;
        }
        w2 = w1;
        w1 = w_new;
    }

    result[idx + 1] = cabs2(w1, 0.0f); // Out-of-bounds write
}
