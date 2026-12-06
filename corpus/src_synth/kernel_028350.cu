// task: Batched 20 MFCC computation with different liftering coefficients per batch item (half)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_data[batch_size * mfcc_dim]: input MFCC data, float
//         out_data[batch_size * mfcc_dim]: output MFCC data, float
//         lifter_coeffs[batch_size]: liftering coefficients, float
// bounds: 0 <= i < batch_size, 0 <= j < mfcc_dim
// launch: (mfcc_dim + blockDim.x - 1) / blockDim.x, blockDim.y = batch_size
extern "C" __global__ void kernel_entry(float* in_data, float* out_data, float* lifter_coeffs, int batch_size, int mfcc_dim) {
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= batch_size) return;

    for (int j = 0; j < mfcc_dim; ++j) {
        const int idx = i * mfcc_dim + j;
        const float lifter_coeff = lifter_coeffs[i];
        out_data[idx] = in_data[idx + 1]; // Out-of-bounds read
    }
}
