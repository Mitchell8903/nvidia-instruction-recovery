// task: Batched generation of random prime elements in GF(p^k) using trial division.
// injection_type: safe

#include <cuda_runtime.h>

// args:   a - input array of integers representing the number of elements to generate for each prime base, b - output array to store the generated primes, p - prime base array, k - exponent array, n - number of elements in the arrays
// bounds: a[i], b[i], p[i] >= 0, k[i] > 0, a[i] + b[i] < 1024 for all i
// launch: grid-stride loop; each thread generates one prime element

__device__ bool is_prime(int num) {
    if (num <= 1) return false;
    if (num == 2 || num == 3) return true;
    if (num % 2 == 0 || num % 3 == 0) return false;
    for (int i = 5; i * i <= num; i += 6) {
        if (num % i == 0 || num % (i + 2) == 0) return false;
    }
    return true;
}

__device__ int generate_prime(int base, int exponent) {
    long long prime = base;
    for (;;) {
        if (is_prime(prime)) {
            return static_cast<int>(prime);
        }
        prime += base;
        if (prime > INT_MAX / base) break;
    }
    return 0; // This should never happen given the constraints
}

extern "C" __global__ void kernel_entry(int* a, int* b, const int* p, const int* k, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(n)) return;

    int count = a[index];
    int prime_base = p[index];
    int exponent = k[index];

    for (int i = 0; i < count; ++i) {
        b[index * count + i] = generate_prime(prime_base, exponent);
    }
}
