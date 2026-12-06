// task: Beamforming delay-and-sum for microphone array (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input, const int* delays, const int num_elements, const int num_samples) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_idx >= static_cast<long long>(num_elements * num_samples)) {
        return;
    }

    int element_idx = global_idx / num_samples;
    int sample_idx = global_idx % num_samples;

    float sum = 0.0f;
    for (int i = 0; i < num_elements; ++i) {
        long long input_idx = static_cast<long long>(element_idx * num_samples + sample_idx - delays[i]);
        if (input_idx >= 0 && input_idx < num_elements * num_samples) {
            sum += input[input_idx];
        }
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
    output[global_idx] = sum;
}
