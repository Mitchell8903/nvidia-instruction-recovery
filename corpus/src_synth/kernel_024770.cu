// task: Compute feature importance scores based on squared coefficients (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   feature_count: number of features (int)
// bounds: feature_count > 0
// launch: block size of at least 1, grid size of at least 1
extern "C" __global__ void kernel_entry(int* coefficients, float* scores, int feature_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < feature_count) {
        scores[idx] = coefficients[idx] * coefficients[idx];
    }
}
