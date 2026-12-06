// task: Big integer multiplication (A * B) for 1024-bit values using Karatsuba method.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - pointer to first 1024-bit number in shared memory, B - pointer to second 1024-bit number in shared memory, result - pointer to result in global memory
// bounds: A and B are arrays of 512 long long values each. Result is a array of 1024 long long values.
// launch: Grid size should be at least (512 + block_size - 1) / block_size, block size should be a power of 2

__device__ void karatsuba(long long *a, long long *b, long long *result, int start, int len) {
    if (len == 1) {
        result[start] = a[start] * b[start];
        return;
    }

    int mid = len / 2;

    __shared__ long long x0[512], y0[512], z0[512], temp[512];

    for (int i = 0; i < mid; ++i) {
        x0[i] = a[start + i];
        y0[i] = b[start + i];
    }
    __syncthreads();

    long long x1 = 0, y1 = 0;
    for (int i = mid; i < len; ++i) {
        x1 += a[start + i];
        y1 += b[start + i];
    }

    karatsuba(x0, y0, z0, 0, mid);
    karatsuba(&a[start + mid], &b[start + mid], temp, 0, len - mid);

    long long carry = 0;
    for (int i = 0; i <= len; ++i) { // Out-of-bounds write
        result[start + i] = z0[i] + temp[i] + carry;
        if (result[start + i] < z0[i] || result[start + i] < temp[i]) carry = 1;
        else carry = 0;
    }

    karatsuba(x0, &y1, temp, 0, mid);
    for (int i = 0; i < mid; ++i) {
        result[start + mid + i * 2] += temp[i];
        if (result[start + mid + i * 2] < temp[i]) carry = 1;
        else carry = 0;
    }

    karatsuba(&x1, y0, temp, 0, len - mid);
    for (int i = 0; i < mid; ++i) {
        result[start + (mid + i) * 2] += temp[i];
        if (result[start + (mid + i) * 2] < temp[i]) carry = 1;
        else carry = 0;
    }
}

extern "C" __global__ void kernel_entry(long long *A, long long *B, long long *result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 512) return;

    karatsuba(A, B, result, idx * 512, 512);
}
