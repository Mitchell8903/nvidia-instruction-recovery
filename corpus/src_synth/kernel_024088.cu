// task: Laguerre's method for float polynomial, using `__device__` function for complex division
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float complex_div(float a, float b, float c, float d) {
    float denominator = (b * b) + (4.0f * a * c);
    return ((-b + sqrt(denominator)) / (2.0f * a));
}

extern "C" __global__ void kernel_entry(const float* poly_coefficients, const float* initial_guesses, float* roots, int num_roots, int max_iterations) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= num_roots) return;

    float x = initial_guesses[i];
    for (int iter = 0; iter < max_iterations; ++iter) {
        float sum_numerator = 0.0f;
        float sum_denominator = 0.0f;

        int n = num_roots - i;
        for (int k = 0; k <= n; ++k) {
            sum_numerator += poly_coefficients[k] * pow(x, k);
            if (k > 0) {
                sum_denominator += k * poly_coefficients[k] * pow(x, k - 1);
            }
        }

        float derivative = sum_numerator + complex_div(sum_numerator, n, sum_denominator, sum_numerator);

        x -= sum_numerator / (derivative - (sum_numerator * sum_numerator / (2.0f * sum_denominator)));
    }

    roots[i] = x; // Race condition here due to missing __syncthreads()
}
