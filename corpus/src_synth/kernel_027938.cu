// task: Compute spectral rolloff for `float` audio frame
// injection_type: safe

#include <cuda_runtime.h>

// args:   audio_frame: pointer to input audio frame (length is blockDim.x * gridDim.x)
// bounds: audio_frame points to a valid float array of length at least blockDim.x * gridDim.x
// launch: kernel should be launched with gridDim.x = number_of_frames, blockDim.x = samples_per_frame

extern "C" __global__ void kernel_entry(const float* audio_frame, float* rolloff) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    const int N = 256; // Fixed frame size
    float sum = 0.0f;
    for (int i = 1; i < N; ++i) {
        if (audio_frame[idx * N + i] > audio_frame[idx * N]) {
            sum += 1.0f;
        }
    }

    rolloff[idx] = sum / (N - 1);
}
