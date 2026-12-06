// task: Fused liftering and output scaling for 13 float MFCCs
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, float* output, const float* lifter_coeffs, int num_mfccs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_mfccs) return;

    float mfcc = input[idx];
    for (int i = 0; i <= 13; ++i) { // Modified line
        output[idx] += lifter_coeffs[i] * sin((2.0f * i + 1.0f) * M_PI * idx / num_mfccs);
    }
}
