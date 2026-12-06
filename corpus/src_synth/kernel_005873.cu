// task: Compute big integer GCD (Greatest Common Divisor) for 512-bit integers.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ unsigned int gcd(unsigned int a, unsigned int b) {
    while (b != 0) {
        unsigned int t = b;
        b = a % b;
        a = t;
    }
    return a;
}

extern "C" __global__ void kernel_entry(
    const unsigned long long* x, 
    const unsigned long long* y, 
    unsigned long long* result,
    size_t count) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    unsigned long long a = x[idx];
    unsigned long long b = y[idx];

    // Extract high and low 32 bits
    unsigned int a_hi = (unsigned int)(a >> 32);
    unsigned int a_lo = (unsigned int)a;
    unsigned int b_hi = (unsigned int)(b >> 32);
    unsigned int b_lo = (unsigned int)b;

    // Compute GCD for high and low parts
    unsigned int gcd_hi = gcd(a_hi, b_hi);
    __syncthreads(); // Add synchronization barrier here
    unsigned int gcd_lo = gcd(a_lo, b_lo);

    // Combine the results
    result[idx] = ((unsigned long long)gcd_hi << 32) | (unsigned long long)gcd_lo;
}
