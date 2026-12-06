// task: Forward 2x2 integer DCT (int16)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input buffer of size 4 elements (2x2), out: output buffer of size 4 elements (2x2)
// bounds: gridDim.x * blockDim.x >= 1, blockDim.x is a power of two and <= 16
// launch: in and out buffers must be allocated and accessible on the device

extern "C" __global__ void kernel_entry(const short* in, short* out) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= 4) return;

    short a00 = in[idx];
    short a01 = in[(idx / 2) * 2 + (idx % 2)]; // Original
    short a10 = in[idx + 3];                   // Modified to out-of-bounds read
    short a11 = in[(idx / 2 + 1) * 2 + (idx % 2)];

    // DCT matrix
    const short M[4][4] = {
        {2, 2, 2, 2},
        {2, -2, 0, 0},
        {0, 0, 2, -2},
        {2, 0, -2, 0}
    };

    short c00 = M[0][0] * a00 + M[0][1] * a01 + M[0][2] * a10 + M[0][3] * a11;
    short c01 = M[1][0] * a00 + M[1][1] * a01 + M[1][2] * a10 + M[1][3] * a11;
    short c10 = M[2][0] * a00 + M[2][1] * a01 + M[2][2] * a10 + M[2][3] * a11;
    short c11 = M[3][0] * a00 + M[3][1] * a01 + M[3][2] * a10 + M[3][3] * a11;

    out[idx] = (c00 + 1) / 4;
}
