// task: Apply a wavelet-based de-noising filter with soft thresholding (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_data: pointer to input data array (float)
// bounds: input_data has a size of at least gridDim.x * blockDim.x
// launch: 1D block, 1D grid
extern "C" __global__ void kernel_entry(float* output_data, const float* input_data, float threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check for shared memory access (none needed here)
    
    if (idx < blockDim.x * gridDim.x) {
        float value = input_data[idx];
        if (value > 0) {
            output_data[idx] = value > threshold ? value : threshold;
        } else {
            output_data[idx] = value < -threshold ? value : -threshold;
        }
    }
}
