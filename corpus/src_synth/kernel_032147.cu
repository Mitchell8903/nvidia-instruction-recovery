// task: Feature scaling for time series (float, min-max normalization, in-place).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float min_val, float max_val, int length) {
    const long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_idx >= length) {
        return;
    }

    // Perform min-max normalization
    input[global_idx] = (input[global_idx] - min_val) / (max_val - min_val);
}
