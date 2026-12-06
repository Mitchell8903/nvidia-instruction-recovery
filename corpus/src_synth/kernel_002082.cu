// task: Compute 1D batched C2R double IFFT (Cooley-Tukey)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double *input, double *output, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Cooley-Tukey IFFT initialization
    int m = 1;
    while (m < n) {
        int k = 0;
        double W_real = cos(2.0 * M_PI / (double)(m * 2));
        double W_imag = -sin(2.0 * M_PI / (double)(m * 2));

        while (k < n) {
            for (int j = 0; j < m; ++j) {
                long long even_idx = k + j;
                long long odd_idx = even_idx + m;

                double even_real = input[even_idx * 2];
                double even_imag = input[even_idx * 2 + 1];
                double odd_real = input[odd_idx * 2];
                double odd_imag = input[odd_idx * 2 + 1];

                double t_real = W_real * odd_real - W_imag * odd_imag;
                double t_imag = W_real * odd_imag + W_imag * odd_real;

                output[even_idx * 2] = even_real + t_real;
                output[even_idx * 2 + 1] = even_imag + t_imag;
                output[odd_idx * 2] = even_real - t_real;
                output[odd_idx * 2 + 1] = even_imag - t_imag;
            }

            k += m * 2;
        }
        m *= 2;
    }

    // Scaling
    for (int i = 0; i < n; ++i) {
        output[i * 2] /= n;
        output[i * 2 + 1] /= n;
    }
}
