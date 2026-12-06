// task: Extract 8x8 LL subband from Haar wavelet coefficients (3 levels deep) for wHash
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in: input Haar wavelet coefficients, out: output 8x8 LL subband
// bounds: in is a 256x256 array of floats, out is an 8x8 array of floats
// launch: gridDim.x * blockDim.x >= 256, gridDim.y * blockDim.y >= 256

extern "C" __global__ void kernel_entry(float* in, float* out) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= 256) return;

    int row = idx / 16;
    int col = idx % 16;

    // Compute the indices for the LL subband
    int ll_row = row / 4 * 8 + row % 4;
    int ll_col = col / 4 * 8 + col % 4;

    if (ll_row < 256 && ll_col < 256) {
        out[ll_row * 256 + ll_col] = in[idx]; // Out-of-bounds write
    }
}
