// task: Float 1D Spectrogram with Blackman window using __shfl_sync for window application
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_signal: input audio signal (float*), out_spectrogram: output spectrogram (float*), window_size: int, num_frames: int
// bounds: window_size > 0, num_frames >= 1
// launch: blockDim.x = window_size, gridDim.x = num_frames
extern "C" __global__ void kernel_entry(float* in_signal, float* out_spectrogram, int window_size, float* blackman_window) {
    const int frame_idx = blockIdx.x;
    const int sample_idx = threadIdx.x;

    if (frame_idx >= gridDim.x || sample_idx >= blockDim.x) return;

    const long long signal_offset = static_cast<long long>(frame_idx) * window_size + sample_idx;
    float sum = 0.0f;

    for (int i = 0; i < window_size; ++i) {
        const int idx = signal_offset - window_size / 2 + i;
        if (idx >= 0 && idx < static_cast<long long>(window_size)) {
            sum += __shfl_sync(0xFFFFFFFF, in_signal[idx] * blackman_window[i], i);
        }
    }

    out_spectrogram[frame_idx * blockDim.x + sample_idx] = sum;
}
