// task: Load forecasting feature extraction (time series decomposition, float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input_time_series, int n_elements, float* output_features) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_elements - 11) return;

    // Example feature extraction: Moving average over the next 12 elements
    float sum = 0.0f;
    for (int i = 0; i < 13; ++i) {  // Out-of-bounds write here
        sum += input_time_series[idx + i];
    }
    output_features[idx] = sum / 12.0f;
}
