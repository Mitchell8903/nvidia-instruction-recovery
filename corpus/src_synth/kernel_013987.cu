// task: Float 1D Frequency Shift Keying (FSK) demodulation (tone detection)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_signal - float* - Pointer to the input signal array
// bounds: input_size is a positive integer
// launch: Grid size should be 1, block size can vary based on input size

extern "C" __global__ void kernel_entry(float* input_signal, int input_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_size) return;

    float current_sample = input_signal[idx];
    // Placeholder for FSK demodulation logic
    // For demonstration, we'll simply threshold the signal to detect tones
    float threshold = 0.5f;
    bool is_tone = (current_sample > threshold);

    // Store the result in shared memory
    __shared__ bool tone_detected[256];
    tone_detected[threadIdx.x] = is_tone;

    // Introduce barrier divergence by moving sync inside a branch
    if (threadIdx.x < blockDim.x) {
        __syncthreads();
    }

    // Write the result to global memory if this thread's block is the last one
    if (threadIdx.x == 0 && blockIdx.x == gridDim.x - 1) {
        int global_idx = input_size - blockDim.x + threadIdx.x;
        input_signal[global_idx] = static_cast<float>(tone_detected[threadIdx.x]);
    }
}
