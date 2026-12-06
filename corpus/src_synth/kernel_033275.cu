// task: Compute 256-bit Miller-Rabin test, 80 iterations (maximum security for P-256 primes)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char *input,
    char *output,
    int input_size,
    long long prime_p,
    long long base_a) {

    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= input_size) return;

    char *in = input + tid;
    char *out = output + tid;

    // Miller-Rabin test for P-256 prime
    bool is_prime = true;
    for (int i = 0; i < 80 && is_prime; ++i) {
        long long a_power = 1;
        long long temp = base_a % prime_p;
        for (long long j = 0; j < 256; ++j) {
            a_power = (a_power * temp) % prime_p;
        }
        if (a_power != 1 && a_power != (prime_p - 1)) {
            is_prime = false;
        }
    }

    out[0] = is_prime ? 'T' : 'F';
}
