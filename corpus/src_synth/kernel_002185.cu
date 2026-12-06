// task: Execute inverse bit-reversal permutation for 1D float2 IFFT input
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - pointer to float2 IFFT input, n - size of the array
// bounds: n must be a power of 2
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float2* data, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Bit-reversal permutation
    unsigned int rev_idx = 0;
    for (unsigned int s = n / 2; s > 0; s >>= 1) {
        if ((idx & s) != 0) {
            rev_idx |= s;
        }
    }

    if (rev_idx < idx) {
        float2 temp = data[idx];
        data[idx] = data[rev_idx];
        data[rev_idx + 1] = temp; // OOB write here
    }
}
