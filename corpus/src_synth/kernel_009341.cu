// task: Calculate R-squared statistic for linkage disequilibrium, single chromosome.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A pointer to an array of genotype counts (int), B pointer to another array of genotype counts (int)
// bounds: Each array has at least 4 elements.
// launch: Grid stride loop, block size must be 1x1x1, grid size depends on array size.
extern "C" __global__ void kernel_entry(int* A, int* B) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= 4) return;

    const int a0 = A[0];
    const int a1 = A[1];
    const int b0 = B[0];
    const int b1 = B[1];

    const int a_total = a0 + a1;
    const int b_total = b0 + b1;
    const long long n = static_cast<long long>(a_total * b_total);

    const double p_a = static_cast<double>(a_total) / n;
    const double q_a = 1.0 - p_a;
    const double p_b = static_cast<double>(b_total) / n;
    const double q_b = 1.0 - p_b;

    const double E_ab_00 = p_a * q_a * p_b * q_b * n;
    const double E_ab_01 = p_a * q_a * p_b * q_b * n;
    const double E_ab_10 = p_a * q_a * p_b * q_b * n;
    const double E_ab_11 = p_a * q_a * p_b * q_b * n;

    const double O_ab_00 = a0;
    const double O_ab_01 = a1;
    const double O_ab_10 = b0 + 1; // Shift index by +1
    const double O_ab_11 = b1;

    const double numerator = E_ab_00 * (O_ab_00 - E_ab_00) + E_ab_01 * (O_ab_01 - E_ab_01) +
                            E_ab_10 * (O_ab_10 - E_ab_10) + E_ab_11 * (O_ab_11 - E_ab_11);
    const double denominator = n * (p_a * q_a * p_b * q_b);

    const double r_squared = numerator / denominator;

    // Store the result in A for simplicity
    A[index] = static_cast<int>(r_squared);
}
