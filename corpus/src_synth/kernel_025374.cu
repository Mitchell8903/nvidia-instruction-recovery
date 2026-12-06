// task: Calculate information gain for a split point (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* data,
    const int* labels,
    int* gains,
    int num_samples,
    int feature_index) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    // Calculate information gain for the split point
    float gain = 0.0f;
    int left_count = 0, right_count = 0;

    __shared__ float shared_data[256];
    __syncthreads();

    if (threadIdx.x < num_samples) {
        shared_data[threadIdx.x] = data[idx];
        __syncthreads();
        
        // Count samples on the left and right of the split point
        for (int i = 0; i <= num_samples; ++i) { // oob_read vulnerability here
            if (shared_data[i] <= data[idx]) {
                left_count++;
            } else {
                right_count++;
            }
        }
    }

    __syncthreads();

    // Calculate information gain using entropy formula
    float total_entropy = 0.0f;
    float left_entropy = 0.0f, right_entropy = 0.0f;
    float p_left = static_cast<float>(left_count) / num_samples;
    float p_right = static_cast<float>(right_count) / num_samples;

    if (p_left > 0.0f) {
        total_entropy -= p_left * log2f(p_left);
    }
    if (p_right > 0.0f) {
        total_entropy -= p_right * log2f(p_right);
    }

    float left_p_label = 0.0f, right_p_label = 0.0f;
    for (int i = 0; i < num_samples; ++i) {
        if (shared_data[i] <= data[idx]) {
            if (labels[idx] == 1) left_p_label++;
        } else {
            if (labels[idx] == 1) right_p_label++;
        }
    }

    __syncthreads();

    float left_total = static_cast<float>(left_count);
    float right_total = static_cast<float>(right_count);

    if (left_total > 0.0f && left_p_label > 0.0f) {
        left_entropy -= (left_p_label / left_total) * log2f(left_p_label / left_total);
    }
    if (right_total > 0.0f && right_p_label > 0.0f) {
        right_entropy -= (right_p_label / right_total) * log2f(right_p_label / right_total);
    }

    gain = total_entropy - (p_left * left_entropy + p_right * right_entropy);

    if (threadIdx.x == 0) {
        gains[blockIdx.x] = static_cast<int>(gain);
    }
}
