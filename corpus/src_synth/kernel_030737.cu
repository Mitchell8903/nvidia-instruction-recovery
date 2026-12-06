// task: FFT 1D complex-to-complex transform (complex float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x - input/output array of complex floats
// bounds: N - size of the array, must be power of two
// launch: gridDim.x * blockDim.x = N / 2

extern "C" __global__ void kernel_entry(float* x, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float t_real = x[idx];
    float t_imag = 0.0f;

    for (int s = N / 2; s > 0; s >>= 1) {
        int m = idx ^ s;
        float angle = -2 * M_PI * m / N;
        float wr = cos(angle);
        float wi = sin(angle);

        float r_real = t_real + t_imag * wr;
        float r_imag = t_real * wi - t_imag;

        x[idx] = r_real;
        x[idx + s] = r_imag;

        t_real = t_real - t_imag * wr;
        t_imag = t_real * wi - t_imag;
    }
}
