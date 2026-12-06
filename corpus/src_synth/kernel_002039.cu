// task: Generate 1D FFT twiddle factors for double2 data
// injection_type: safe

#include <cuda_runtime.h>

// args:   N - number of elements (power of 2)
// bounds: N must be a power of 2, N > 0
// launch: gridDim.x * blockDim.x == N

extern "C" __global__ void kernel_entry(double* input, double* output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) {
        return;
    }

    double2 twiddle_factor;
    double angle = -2.0 * M_PI * idx / N;
    twiddle_factor.x = cos(angle);
    twiddle_factor.y = sin(angle);

    output[idx] = static_cast<double>(twiddle_factor.x);
}
