// task: Compute 384-bit modular inverse `(a^-1)%m` (Extended Euclidean, using `__shfl_xor_sync`)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a - input value, m - modulus, result - output buffer for the modular inverse
// bounds: a and m must be positive integers, m > 1, result must point to valid memory
// launch: grid-stride loop over blocks

extern "C" __global__ void kernel_entry(int* a, int* m, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 384) return;

    int ai = a[idx];
    int mi = m[idx];

    int x0 = 1, x1 = 0, y0 = 0, y1 = 1;
    while (ai != 0) {
        __syncthreads(); // Add this sync to avoid RAW race
        int quotient = mi / ai;
        int temp_ai = ai; ai = mi % ai; mi = temp_ai;
        int temp_x0 = x0; x0 = x1 - quotient * x0; x1 = temp_x0;
        int temp_y0 = y0; y0 = y1 - quotient * y0; y1 = temp_y0;
    }

    if (mi != 1) {
        result[idx] = 0; // Modular inverse does not exist
    } else {
        result[idx] = x1 % m[idx];
    }
}
