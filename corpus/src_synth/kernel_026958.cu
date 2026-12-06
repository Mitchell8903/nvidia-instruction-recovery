// task: Detect spread spectrum `float` watermark in DWT domain using correlation with reference.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* dwt_data, float* ref_watermark, float* output_result) {
    const int DWT_SIZE = blockDim.x * gridDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= DWT_SIZE) return;

    float sum = 0.0f;
    for (int i = 0; i <= DWT_SIZE; ++i) { // Change '<' to '<='
        sum += dwt_data[idx + i] * ref_watermark[i]; // Shift index by +1
    }

    output_result[idx] = sum;
}
