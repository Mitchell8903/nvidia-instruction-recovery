// task: Forward 4x4 integer DCT (int16 coefficients)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const short* input, short* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 16) return;

    // DCT matrix for a 4x4 block
    static const float dct_matrix[16] = {
        0.35355f,  0.49039f,  0.41573f,  0.17677f,
       -0.24158f,  0.83652f, -0.28867f, -0.43339f,
       -0.59083f, -0.28867f,  0.24158f,  0.83652f,
        0.17677f,  0.41573f,  0.49039f,  0.35355f
    };

    float sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            const int in_idx = idx + i * 4 + j + 1; // Out-of-bounds read
            sum += input[in_idx] * dct_matrix[i * 4 + j];
        }
    }

    output[idx] = static_cast<short>(sum);
}
