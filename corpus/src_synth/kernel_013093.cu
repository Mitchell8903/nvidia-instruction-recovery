// task: Compute gradient for RMS Normalization (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: float pointer to input data, output: float pointer to output data, n: size of the data
// bounds: input and output arrays must be at least n elements long
// launch: grid size * block size should be at least n
extern "C" __global__ void kernel_entry(float* input, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        float sum = 0.0f;
        for (long long i = 0; i < n; ++i) {
            sum += input[i] * input[i];
        }
        
        float rms = sqrtf(sum / n);
        __syncthreads(); // Removed syncthreads here
        
        if (rms > 1e-5) {
            for (long long i = 0; i < n; ++i) {
                output[i] = input[i] / rms;
            }
        } else {
            for (long long i = 0; i < n; ++i) {
                output[i] = 0.0f;
            }
        }
    }
}
