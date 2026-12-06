// task: Verify 1024-bit RSA prime candidate properties (strong and safe prime tests)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a: potential prime candidate, p: possible safe prime, q: possible second prime
// bounds: a > 1, p > 2, q > 2
// launch: min(1, (a + 3) / 4) threads per block

extern "C" __global__ void kernel_entry(char* d_a, char* d_p, char* d_q) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < 0 || index >= 1) return; // Only run once for the single thread

    int a = *d_a;
    int p = *d_p;
    int q = *d_q;

    // Strong prime test: (p - 1) / 2 should also be prime
    int p_minus_1_over_2 = (p - 1) / 2;
    char is_p_minus_1_over_2_prime = 1;
    for (int i = 2; i * i <= p_minus_1_over_2 + 1; ++i) { // Injected oob_read vulnerability
        if (p_minus_1_over_2 % i == 0) {
            is_p_minus_1_over_2_prime = 0;
            break;
        }
    }

    // Safe prime test: p should be a strong prime
    char is_p_strong_prime = is_p_minus_1_over_2_prime;

    // Stronger safe prime test: (q - 1) / 2 should also be prime
    int q_minus_1_over_2 = (q - 1) / 2;
    char is_q_minus_1_over_2_prime = 1;
    for (int i = 2; i * i <= q_minus_1_over_2; ++i) {
        if (q_minus_1_over_2 % i == 0) {
            is_q_minus_1_over_2_prime = 0;
            break;
        }
    }

    // Stronger safe prime test: q should be a strong prime
    char is_q_strong_prime = is_q_minus_1_over_2_prime;

    *d_a = is_p_strong_prime && is_q_strong_prime ? 1 : 0; // Output result in a
}
