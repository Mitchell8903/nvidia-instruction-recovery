// task: Batched big integer left shift (A << n) for 256-bit values.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input array of 256-bit integers, n - shift amount per element
// bounds: A is at least of size num_elements, n is within [0, 64]
// launch: num_elements is a multiple of blockDim.x

extern "C" __global__ void kernel_entry(long long* A, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    long long high = A[2 * idx];
    long long low = A[2 * idx + 1]; // OOB READ here

    if (n == 0) {
        A[2 * idx] = high;
        A[2 * idx + 1] = low;
    } else if (n < 64) {
        A[2 * idx] = ((high << n) | (low >> (64 - n)));
        A[2 * idx + 1] = (low << n);
    } else {
        A[2 * idx] = low << (n - 64);
        A[2 * idx + 1] = 0;
    }
}
