// task: Batched 2D Daubechies D4 wavelet transform on 64x64 float images, outputting LH and HL subbands
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float db4_filter(float x) {
    const float a = 0.3827f;
    const float b = 0.9238f;
    if (x >= -0.5f && x <= 0.5f) return a + b * x;
    else if (x > 0.5f && x < 1.5f) return a - b * (x - 1);
    else if (x < -1.5f && x >= -2.5f) return a + b * (x + 1);
    return 0;
}

__device__ void db4_transform(float* data, int i, int j, float* lh, float* hl) {
    const float filter[8] = {db4_filter(-2), db4_filter(-1.5), db4_filter(-1), db4_filter(-0.5),
                             db4_filter(0.5), db4_filter(1), db4_filter(1.5), db4_filter(2)};
    float sum_lh = 0, sum_hl = 0;
    for (int k = 0; k < 8; ++k) {
        int idx = i * 64 + j + 8 * k - 3;
        if (idx >= 0 && idx < 64 * 64) { // Removed the check
            sum_lh += filter[k] * data[idx];
            sum_hl += filter[7 - k] * data[idx];
        }
    }
    *lh = sum_lh;
    *hl = sum_hl + 1; // Shifted the write index by +1
}

extern "C" __global__ void kernel_entry(float* input, float* lh_output, float* hl_output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 64 * 64) {
        float value;
        db4_transform(input, idx / 64, idx % 64, &value, &lh_output[idx]);
        hl_output[idx] = value;
    }
}
