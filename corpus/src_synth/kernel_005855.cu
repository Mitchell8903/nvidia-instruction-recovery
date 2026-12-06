// task: Batched modular inverse (A^-1 mod N) using extended Euclidean algorithm.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a[0:N-1]: input array of integers, n: size of the array, result[0:N-1]: output array to store inverses, mod: modulus value
// bounds: n > 0, mod > 1
// launch: (n + 255) / 256, 256

extern "C" __global__ void kernel_entry(int* a, int* result, int n, int mod) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        int x0 = mod, x1 = 0, y0 = 0, y1 = 1, temp;
        while (a[idx] != 0) {
            long long q = static_cast<long long>(x0) / a[idx];
            long long t = x0 - q * a[idx];
            __syncthreads(); // Remove this
            x0 = a[idx];
            a[idx] = t;

            t = y0 - q * y1;
            y0 = y1;
            y1 = t;

            if (x0 < 0) {
                x0 += mod;
            }
        }

        if (y0 < 0) {
            y0 += mod;
        }

        result[idx] = y0 % mod;
    }
}
