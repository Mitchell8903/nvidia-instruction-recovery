// task: Audio watermarking detection (float, correlation-based)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   audio_signal: input audio signal (float*), watermarked_audio: audio with watermark (float*), template_watermark: watermark template (float*), output: detection result (int*)
// bounds: audio_signal length is N, watermarked_audio length is M, template_watermark length is T
// launch: grid size: (M - T + 1) / blockDim.x, block size: blockDim.x

__device__ float correlate(const float* signal, const float* watermark, int signal_len, int watermark_len, int offset) {
    float sum = 0.0f;
    for (int i = 0; i < watermark_len; ++i) {
        int idx_signal = offset + i;
        if (idx_signal >= 0 && idx_signal < signal_len) {
            sum += signal[idx_signal] * watermark[i];
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* audio_signal, float* watermarked_audio, float* template_watermark, int* output, int N, int M, int T) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M - T + 1) {
        float max_correlation = correlate(watermarked_audio, template_watermark, M, T, idx);
        output[idx] = max_correlation > 0.95 ? 1 : 0; // Removed atomic operation
    }
}
