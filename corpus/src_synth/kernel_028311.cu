// task: Batched 40-channel Mel filter bank with pre-computed filter bounds in global memory
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input audio signal (float*), mel_filters: precomputed Mel filters (float*), num_samples: number of samples in audio signal, filter_count: number of Mel filters
// bounds: 0 <= data[i] <= 1.0 for all i, 0 <= mel_filters[f][i] <= 1.0 for all f, i
// launch: gridDim.x * blockDim.x >= num_samples

__device__ float clamp(float value, float min_val, float max_val) {
    return (value < min_val) ? min_val : ((value > max_val) ? max_val : value);
}

extern "C" __global__ void kernel_entry(float* data, const float* mel_filters, int num_samples, int filter_count) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_id >= static_cast<long long>(num_samples)) return;

    for (int f = 0; f < filter_count; ++f) {
        float sum = 0.0f;
        for (int i = 0; i < num_samples; ++i) {
            float val = data[i];
            float lower_bound = mel_filters[f * num_samples + i] - 0.5f;
            float upper_bound = mel_filters[f * num_samples + i] + 0.5f;
            if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
            sum += (val >= clamp(lower_bound, 0.0f, 1.0f) && val <= clamp(upper_bound, 0.0f, 1.0f)) ? 1.0f : 0.0f;
        }
        data[global_id * filter_count + f] = sum / static_cast<float>(num_samples);
    }
}
