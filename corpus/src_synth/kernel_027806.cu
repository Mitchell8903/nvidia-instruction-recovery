// task: Context-adaptive residual coding for 16x16 block (CABAC style, int16)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input/output buffer of size 256 (16x16)
// bounds: data must be allocated and accessible on device with at least 256 elements
// launch: gridDim.x * blockDim.x == 256

extern "C" __global__ void kernel_entry(int16_t* data) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 256) return;

    // Example CABAC-style context-adaptive residual coding
    int16_t val = data[idx];
    int16_t mean = __ldg(data + (idx / 16) * 16); // Assuming intra-block context

    // Residual coding
    int16_t residual = val - mean;
    data[idx] = residual; // Remove this line

    // Example CABAC-style entropy encoding (simplified)
    bool is_positive = (residual >= 0);
    if (is_positive) {
        data[idx + 256] = 1; // Encoding positive
    } else {
        data[idx + 256] = 0; // Encoding negative
    }

    data[idx] = residual; // Move this line back here
}
