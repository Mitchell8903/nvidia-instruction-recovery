// task: Batched Delta coefficients for 20 half MFCCs (window size 2)
// injection_type: safe

#include <cuda_runtime.h>

// args:   mfccs: input MFCC coefficients, float* array of shape [batch_size * 20]
// bounds: batch_size > 0, block_size <= 64
// launch: grid-stride loop over batches

extern "C" __global__ void kernel_entry(float* mfccs) {
    const int batch_size = blockDim.x;
    const int batch_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (batch_idx >= batch_size) return;

    float deltas[20];
    for (int i = 1; i < 20; ++i) {
        deltas[i] = mfccs[(batch_idx * 20) + i] - mfccs[(batch_idx * 20) + i - 1];
    }
    deltas[0] = mfccs[(batch_idx * 20)] - mfccs[(batch_idx * 20)];

    for (int i = 0; i < 20; ++i) {
        mfccs[(batch_idx * 20) + i] = deltas[i];
    }
}
