// task: Acoustic feedback suppression using adaptive notch filters (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   audio_data: input audio signal data
// bounds: audio_data must be aligned to block size and block size must be power of 2
// launch: gridDim.x * blockDim.x must be at least the length of audio_data

__device__ float adaptive_notch_filter(float sample, float* coefficients) {
    static __shared__ float shared[128];
    
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Load data into shared memory
    if (gid < blockDim.x * gridDim.x) {
        shared[tid] = sample;
    }
    // __syncthreads(); // Removed syncthreads here
    
    // Apply adaptive notch filter
    float filtered_sample = 0.0f;
    for (int i = 1; i <= 64; ++i) {
        if (gid + i < blockDim.x * gridDim.x) {
            filtered_sample += coefficients[i] * shared[tid - i];
        }
    }
    
    return filtered_sample;
}

extern "C" __global__ void kernel_entry(float* audio_data, float* coefficients) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (gid < gridDim.x * blockDim.x) {
        audio_data[gid] = adaptive_notch_filter(audio_data[gid], coefficients);
    }
}
