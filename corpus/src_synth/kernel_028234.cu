// task: Batched STFT processing: window + FFT + power for half
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* input, char* output, int batch_size, int num_frames, int frame_size, float* window) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * num_frames) return;

    long long b = idx / num_frames;
    long long f = idx % num_frames;
    long long w_start = f * frame_size;

    // Initialize shared memory for FFT input
    __shared__ float fft_input[256];
    if (threadIdx.x < frame_size) {
        int global_idx = b * frame_size + w_start + threadIdx.x;
        if (global_idx < batch_size * frame_size) {
            fft_input[threadIdx.x] = static_cast<float>(*(input + global_idx)) * window[threadIdx.x];
        } else {
            fft_input[threadIdx.x] = 0.0f;
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); }

    // Perform FFT (simplified example, actual FFT code needed)
    for (int s = 1; s < frame_size; s *= 2) {
        int i = threadIdx.x & (s - 1);
        if (i % 2 == 0) {
            fft_input[i] += fft_input[i + s];
        } else {
            fft_input[i] -= fft_input[i + s];
        }
    }

    // Calculate power spectrum
    float real = fft_input[0];
    float imag = 0.0f;
    for (int i = 1; i < frame_size / 2; ++i) {
        real += fft_input[i] * fft_input[i];
        imag += fft_input[i + frame_size / 2] * fft_input[i + frame_size / 2];
    }

    // Store result
    long long output_idx = b * num_frames + f;
    *(output + output_idx) = static_cast<char>(real);
}
