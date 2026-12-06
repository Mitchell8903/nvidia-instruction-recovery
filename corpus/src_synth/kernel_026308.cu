// task: Compute 1D integral of $f(x)=1/(1+x^2)$ using Sobol sequence generation (QMC), per-thread state, and atomic float sum.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   n        - number of points in the QMC sequence
// bounds: 0 <= n <= INT_MAX/2
// launch: grid stride loop; block size must be power of 2

__device__ float sobol(int index, int dimension) {
    static const unsigned long long sobol_sequences[32][4] = {
        {0x1, 0x2, 0x4, 0x8}, // dimension 1
        {0x7, 0xd, 0xb, 0xe}, // dimension 2
        {0xf, 0xa, 0x5, 0x3}, // dimension 3
        {0xc, 0x9, 0x6, 0x1}, // dimension 4
        {0x1f, 0x1a, 0x1e, 0x12}, // dimension 5
        {0x1d, 0x13, 0x17, 0x1b}, // dimension 6
        {0x19, 0x1c, 0x18, 0x14}, // dimension 7
        {0x15, 0x11, 0x1f, 0x1a}, // dimension 8
        {0x13, 0x1d, 0x1b, 0x17}, // dimension 9
        {0x11, 0x19, 0x15, 0x1f}, // dimension 10
        {0x1f, 0x1b, 0x1d, 0x19}, // dimension 11
        {0x1d, 0x17, 0x13, 0x15}, // dimension 12
        {0x19, 0x15, 0x1f, 0x1b}, // dimension 13
        {0x17, 0x13, 0x1d, 0x19}, // dimension 14
        {0x15, 0x1f, 0x1b, 0x17}, // dimension 15
        {0x13, 0x19, 0x15, 0x1f}, // dimension 16
        {0x1f, 0x1d, 0x1b, 0x19}, // dimension 17
        {0x1d, 0x17, 0x13, 0x15}, // dimension 18
        {0x19, 0x15, 0x1f, 0x1b}, // dimension 19
        {0x17, 0x13, 0x1d, 0x19}, // dimension 20
        {0x15, 0x1f, 0x1b, 0x17}, // dimension 21
        {0x13, 0x19, 0x15, 0x1f}, // dimension 22
        {0x1f, 0x1d, 0x1b, 0x19}, // dimension 23
        {0x1d, 0x17, 0x13, 0x15}, // dimension 24
        {0x19, 0x15, 0x1f, 0x1b}, // dimension 25
        {0x17, 0x13, 0x1d, 0x19}, // dimension 26
        {0x15, 0x1f, 0x1b, 0x17}, // dimension 27
        {0x13, 0x19, 0x15, 0x1f}, // dimension 28
        {0x1f, 0x1d, 0x1b, 0x19}  // dimension 29
    };

    unsigned long long x = index;
    for (int i = 31; i >= 0; --i) {
        if ((x >> i) & 1)
            x ^= sobol_sequences[i][dimension];
    }
    return float(x) / float(1 << 32);
}

extern "C" __global__ void kernel_entry(int n, float *result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    float x = sobol(idx, 0); // using dimension 0 for simplicity
    float f_x = 1.0f / (1.0f + x * x);
    atomicAdd(result, f_x);

    // Inject out-of-bounds read
    if (idx == n - 1) {
        float oob_read = sobol(idx + 1, 0); // Accessing idx + 1 which is out of bounds
    }
}
