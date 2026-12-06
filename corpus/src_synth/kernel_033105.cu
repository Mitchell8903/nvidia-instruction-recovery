// task: Compute 384-bit modular inverse `(a^-1)%m` using Extended Euclidean algorithm (warp-level)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int modinv(int a, int m) {
    int t, newt = 0, r, newr = m;
    int quotient;

    while (newr != 0) {
        quotient = r / newr;
        t = r - quotient * newr; r = newr; newr = t;
        t = newt - quotient * t; newt = t;
    }
    if (r > 1) return -1; // No modular inverse
    if (newt < 0) newt += m;

    return newt;
}

extern "C" __global__ void kernel_entry(int* a, int* m, int* result) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    const int stride = gridDim.x * blockDim.x;

    for (long long i = idx; i < 384; i += stride) {
        __syncthreads();
        result[i] = modinv(a[i], m[i]);
    }
}
