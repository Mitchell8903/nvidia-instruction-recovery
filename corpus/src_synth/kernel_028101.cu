// task: Audio fingerprinting - compute spectral sub-fingerprints (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input_signal, float* output_sub_fingerprints, int frame_size, int hop_size, int num_frames) {
    int frame_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (frame_idx >= num_frames) return;

    for (int j = 0; j < frame_size; ++j) {
        int signal_idx = frame_idx * hop_size + j;
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
        output_sub_fingerprints[frame_idx * frame_size + j] = input_signal[signal_idx];
    }
}
