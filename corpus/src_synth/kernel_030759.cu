// task: Inverse FFT for spectral domain convolution (complex double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double2* input, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    double re = 0.0, im = 0.0;
    for (long long k = 0; k < N; ++k) {
        double angle = -2.0 * M_PI * idx * k / N;
        double cos_val = cos(angle);
        double sin_val = sin(angle);
        re += input[k].x * cos_val + input[k].y * sin_val;
        im -= input[k].x * sin_val + input[k].y * cos_val;
    }

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    input[idx] = make_double2(re / N, im / N);
}
