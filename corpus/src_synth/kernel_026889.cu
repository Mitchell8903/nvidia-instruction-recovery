// task: Binarize 8x8 float DCT coefficients based on their entropy (compared to threshold) for pHash
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* dct_coeffs, float threshold, unsigned char* binarized_coeffs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 64) return;

    __shared__ float shared_dct[64];
    shared_dct[threadIdx.x] = dct_coeffs[idx];
    
    float entropy = 0.0f;
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            int block_idx = i * 8 + j;
            if (block_idx == idx) continue;
            float diff = shared_dct[block_idx] - shared_dct[idx];
            entropy += diff * diff;
        }
    }

    binarized_coeffs[idx] = entropy < threshold ? 0 : 1; // Race condition here
}
