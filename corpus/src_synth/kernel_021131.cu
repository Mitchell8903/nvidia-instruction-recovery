// task: Calculate the temporal difference error (TD error) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* rewards, const float* next_values, const float* discounts, const float* values, float* td_errors, int num_elements) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= num_elements) {
        return;
    }
    
    float reward = rewards[index];
    float next_value = next_values[index];
    float discount = discounts[index];
    float value = values[index];
    
    td_errors[index] = reward;  // WAW race here: multiple threads write to td_errors[index]
}
