// task: Compute 384-bit modular inverse `(a^-1)%m` using `unsigned long long` and `__mulhi` for Extended Euclidean
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned long long* a, 
    const unsigned long long* m, 
    unsigned long long* result, 
    int n)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    unsigned long long aa = a[idx];
    unsigned long long mm = m[idx];

    // Extended Euclidean Algorithm to find modular inverse
    unsigned long long u1 = 1, u2 = 0, v1 = 0, v2 = 1;
    while (mm != 0) {
        unsigned long long q = aa / mm;
        unsigned long long temp = aa % mm;
        aa = mm;
        mm = temp;

        temp = u1; u1 = u2 + q * u1; u2 = temp;
        temp = v1; v1 = v2 + q * v1; v2 = temp;
    }

    // Ensure the result is positive
    if (aa != 1) {
        result[idx] = 0; // No modular inverse exists
    } else {
        result[idx] = (v1 % n + n) % n; // Vulnerability: removed atomic and serialised write
    }
}
