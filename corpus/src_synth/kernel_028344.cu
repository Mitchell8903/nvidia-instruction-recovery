// task: Batched 20 MFCC computation, outputting to int16 quantized array
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define FRAME_SIZE 256
#define MEL_BINS 40
#define OUTPUT_SIZE 20 * MEL_BINS

extern "C" __global__ void kernel_entry(
    const char* input,
    int16_t* output,
    int num_frames
) {
    long long global_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_index >= num_frames * FRAME_SIZE) return;

    long long frame_index = global_index / FRAME_SIZE;
    long long mel_index = global_index % MEL_BINS;

    // Example MFCC computation: just a dummy operation
    float mfcc_value = sin(input[global_index] * 0.1f);

    // Introduce barrier divergence
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads();
    }

    // Quantize and store the result
    int16_t quantized_value = static_cast<int16_t>(mfcc_value * 32767);
    output[frame_index * MEL_BINS + mel_index] = quantized_value;
}
