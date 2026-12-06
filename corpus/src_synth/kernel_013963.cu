// task: Float 1D Inverse Short-Time Fourier Transform (ISTFT) (overlap-add)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input[] - input time-domain data array, size N * L
// bounds: input must be a multiple of L in length
// launch: gridDim.x = ceil(N / blockDim.x), blockDim.x = L

extern "C" __global__ void kernel_entry(float* output, const float* input, int N, int L) {
    const long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float sum_real = 0.0f;
    float sum_imag = 0.0f;

    for (int n = 0; n <= L; ++n) { // Change this line
        sum_real += input[i * L + n] * cos(2 * M_PI * i * n / L); // Change this line
        sum_imag += input[i * L + n] * sin(2 * M_PI * i * n / L); // Change this line
    }

    output[i] = sqrt(sum_real * sum_real + sum_imag * sum_imag);
}
