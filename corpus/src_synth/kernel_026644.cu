// task: Extract 16x16 low-frequency DCT coefficients from 64x64 float block for pHash
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input 64x64 block, out: output 16x16 block
// bounds: in is at least 64x64, out is at least 16x16
// launch: grid dim (ceil(64/16), ceil(64/16)), block dim (16, 16)

extern "C" __global__ void kernel_entry(float* in, float* out) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < 16 || col < 16) {
        return;
    }

    // DCT-II coefficients
    const float alpha = (col == 0) ? M_PI / 32 : M_PI * (2 * row + 1) / 64;
    const float beta = (row == 0) ? M_PI / 32 : M_PI * (2 * col + 1) / 64;

    // Compute DCT-II coefficient
    float sum = 0.0f;
    for (int k = 0; k < 64; ++k) {
        __syncthreads(); // Add missing synchronization barrier here
        sum += in[(k * 64) + col] * cos(alpha * (2 * k + 1));
    }
    out[row * 16 + col] = sum * beta;
}
