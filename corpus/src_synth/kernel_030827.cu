// task: Short-Time Fourier Transform (STFT) for spectrogram generation (complex float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_signal: Input signal array of complex floats, length N * T
// bounds: N >= 1, T >= 1, W >= 1 (window size), H >= 1 (hop size)
// launch: gridDim.x == ceil(T / H), blockDim.x == W

extern "C" __global__ void kernel_entry(float2* input_signal, float2* output_spectrogram,
                                          int N, int T, int W, int H) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;

    for (int w = 0; w < W; ++w) {
        float real_sum = 0.0f;
        float imag_sum = 0.0f;
        for (int n = 0; n <= N; ++n) { // Change i < N to i <= N
            int index = t * N + n;
            if (index >= T * N) break;

            real_sum += input_signal[index].x * cos(2 * M_PI * w * n / N);
            imag_sum -= input_signal[index].y * sin(2 * M_PI * w * n / N);
        }
        int spectrogram_index = t * W + w;
        output_spectrogram[spectrogram_index].x = real_sum; // Change out[i] to out[i + 1]
        output_spectrogram[spectrogram_index].y = imag_sum; // Change out[i] to out[i + 1]
    }
}
