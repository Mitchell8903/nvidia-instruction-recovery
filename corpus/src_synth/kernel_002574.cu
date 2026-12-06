// task: Apply inverse bit-reversal permutation for double2 data out-of-place
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_in: input double2 data, d_out: output double2 data, n: number of elements
// bounds: n must be a power of 2
// launch: gridDim.x * blockDim.x must be at least n / 32

extern "C" __global__ void kernel_entry(double2* d_in, double2* d_out, int n) {
    const long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    long long i = tid;
    long long j = 0;
    for (long long s = 1; s < n; s <<= 1) {
        if (i & s) {
            i ^= s;
            j |= s;
        } else {
            j ^= s;
        }
    }

    d_out[j] = d_in[i];
}
