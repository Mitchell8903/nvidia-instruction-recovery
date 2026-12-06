// task: Audio playback speed change using linear interpolation (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data: input audio data
// bounds: input_data must be a pointer to an array of floats, length is at least 2 * num_samples
// launch: grid size = (num_samples + 1) / blockDim.x; block size = min(num_samples, blockDim.x)
extern "C" __global__ void kernel_entry(float* output_data, const float* input_data, int num_samples, float speed_factor) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_samples) {
        const float target_index = idx / speed_factor;
        const int lower_idx = static_cast<int>(target_index);
        const int upper_idx = lower_idx + 1;
        
        if (upper_idx < num_samples) {
            const float t = target_index - lower_idx;
            output_data[lower_idx] = (1.0f - t) * input_data[lower_idx] + t * input_data[upper_idx]; // WAW race here
        } else {
            output_data[lower_idx] = input_data[lower_idx];
        }
    }
}
