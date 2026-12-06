// task: Fused pre-emphasis and Hanning window for half audio frame
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to float array of audio data
// bounds: input points to valid memory
// launch: grid-stride loop, block size must be 128 or less
extern "C" __global__ void kernel_entry(float* input, int frame_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= frame_size / 2) return;

    float pre_emphasis = input[idx] - 0.95f * input[idx - 1];
    float hanning_window = 0.5 * (1.0 - cos(2.0 * M_PI * idx / (frame_size - 1)));
    float result = pre_emphasis * hanning_window;

    __syncthreads();

    // Inject WAW data race by removing atomic protection
    input[idx] = result;  // Non-atomic write instead of atomicAdd, atomicExch, or atomicCAS
}
