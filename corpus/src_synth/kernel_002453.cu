// task: Perform out-of-place C2R IFFT for double2 input to double output (unpacked)
// injection_type: oob_read

// args:   d_in: input data in unpacked complex format (double2), d_out: output buffer, n: number of elements
// bounds: n must be a power of two and multiple of 32
// launch: 1D grid with at least ceil(n/32) blocks, each block processes up to 32 elements

#include <cuda_runtime.h>

__device__ double2 butterfly(double2 a, double2 b, int sign) {
    return make_double2(a.x + sign * b.x, a.y + sign * b.y);
}

extern "C" __global__ void kernel_entry(double2* d_in, double* d_out, int n) {
    long long idx = blockIdx.x * 32 + threadIdx.x;
    // Removed the bounds guard
    // if (idx >= n) return;

    int step = 1;
    while (step < n) {
        double2 x = d_in[idx];
        __syncthreads();
        for (int j = step; j > 0; j >>= 1) {
            double2 y = d_in[idx - j]; // Original line
            double2 result = butterfly(x, y, (j & idx) ? -1 : 1);
            x = make_double2(result.x * 0.5, result.y * 0.5);
            __syncthreads();
        }
        d_out[idx] = x.x;
        step <<= 1;
    }
}
