// task: Per-frame mean normalization of 39 half MFCC features
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, int frame_size, int num_frames) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_frames * frame_size) return;

    long long global_idx = idx * frame_size;
    float sum = 0.0f;
    for (int i = 0; i < frame_size; ++i) {
        sum += static_cast<float>(input[global_idx + i]);
    }
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier

    float mean = sum / frame_size;

    for (int i = 0; i < frame_size; ++i) {
        output[global_idx + i] = input[global_idx + i] - mean;
    }
}
