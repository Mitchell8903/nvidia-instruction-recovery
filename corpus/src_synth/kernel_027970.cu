// task: Phaser effect (float, cascaded all-pass filters, LFO controlled frequencies)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Input signal buffer, output: Output signal buffer, lfo_freq: LFO frequency in Hz, sample_rate: Sample rate in Hz, filter_count: Number of all-pass filters
// bounds: input and output buffers are valid pointers, buffer sizes are multiples of block size, 1 <= filter_count <= 64
// launch: gridDim.x * blockDim.x >= filter_count
extern "C" __global__ void kernel_entry(float* input, float* output, float lfo_freq, int sample_rate, int filter_count) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= filter_count) return;

    __shared__ float shared_input[32];
    __shared__ float shared_output[32];

    const float lfo_phase = fmod(idx * sample_rate / lfo_freq, 1.0f);
    const float alpha = sin(lfo_phase * M_PI * 2);

    shared_input[threadIdx.x] = input[idx];
    if (threadIdx.x < 16) __syncthreads();

    float current = shared_input[threadIdx.x];
    for (int i = 1; i < 32; ++i) {
        if (idx - i >= 0) {
            const float next = shared_output[(threadIdx.x + i) % 32];
            const float diff = current - next;
            current = next + alpha * diff;
        }
    }

    shared_output[threadIdx.x] = current;
    __syncthreads();

    output[idx] = shared_output[threadIdx.x];
}
