// task: Compute Mean Squared Error per output dimension for float.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float mse(float prediction, float target) {
    return (prediction - target) * (prediction - target);
}

extern "C" __global__ void kernel_entry(const float* predictions, const float* targets, float* mse_results, int num_samples, int num_outputs) {
    int sample = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (sample < num_samples) {
        float sum_mse = 0.0f;
        
        for (int output = 0; output <= num_outputs; ++output) { // oob_write
            int idx = sample * num_outputs + output;
            sum_mse += mse(predictions[idx], targets[idx]);
        }
        
        mse_results[sample] = sum_mse / num_outputs;
    }
}
