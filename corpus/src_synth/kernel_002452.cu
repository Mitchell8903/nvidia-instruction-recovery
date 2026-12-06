// task: Perform in-place C2R IFFT for double2 input to double output (packed)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *out, const double2 *in, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 2) return;

    double real = in[idx].x - in[N - idx - 1].y;
    double imag = in[idx].y + in[N - idx - 1].x;

    out[idx] = real / N; // Out of bounds write
    out[N - idx] = imag / N;
}
