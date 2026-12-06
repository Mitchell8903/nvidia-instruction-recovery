// task: Batched voice activity detection based on zero-crossing rate threshold (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   audio_data: input audio data as float array
// bounds: audio_data is at least size gridDim.x * blockDim.x
// launch: 1D block, 1D grid

__device__ int count_zero_crossings(float* audio_data, int start_idx, int end_idx) {
    int count = 0;
    for (int i = start_idx; i < end_idx - 1; ++i) {
        if ((audio_data[i] > 0.0f && audio_data[i + 1] <= 0.0f) || 
            (audio_data[i] < 0.0f && audio_data[i + 1] >= 0.0f)) {
            count++;
        }
    }
    return count;
}

extern "C" __global__ void kernel_entry(float* audio_data, float threshold, int* results) {
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < gridDim.x * blockDim.x) {
        // Remove the conditional guard that serializes writes
        results[global_idx] = count_zero_crossings(audio_data, global_idx, global_idx + 1) > threshold ? 1 : 0;
    }
}
