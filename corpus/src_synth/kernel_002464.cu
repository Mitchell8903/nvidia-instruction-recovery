// task: Generate double2 twiddle factors for 1D IFFT
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input array of complex numbers, out: output array of complex numbers, N: size of the FFT, stride: stride between elements
// bounds: N is a power of 2, stride >= 1
// launch: N must be divisible by blockDim.x * gridDim.x
extern "C" __global__ void kernel_entry(double* in, double* out, int N, int stride) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N / 2) {
        const double angle = -2.0 * M_PI * idx / N;
        const double2 twiddle = make_double2(cos(angle), sin(angle));
        out[idx] = __real__ in[idx] * twiddle.x - __imag__ in[idx] * twiddle.y;
        out[N - idx - 1] = __real__ in[idx] * twiddle.y + __imag__ in[idx] * twiddle.x;
    }
}
