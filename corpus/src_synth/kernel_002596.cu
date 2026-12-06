// task: Perform C2R IFFT for double2 with fused phase calculation (output double)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double2* input, double* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double2 z = input[idx];
    double phase = -2.0 * M_PI * idx / n;

    double real = 0.0;
    double imag = 0.0;

    for (long long k = 0; k < n; ++k) {
        double2 exp_term = make_double2(cos(phase * k), sin(phase * k));
        real += z.x * exp_term.x - z.y * exp_term.y;
        imag += z.x * exp_term.y + z.y * exp_term.x;
    }

    output[idx + 1] = real / n; // Out-of-bounds write
}
