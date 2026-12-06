// task: Detect `int` watermark from audio samples using echo detection (simplified).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   samples: input audio samples, watermarked: output watermarked samples
// bounds: samples is at least 2 * length, watermarked has space for length elements
// launch: grid-stride loop with one thread per element

extern "C" __global__ void kernel_entry(int* samples, int* watermarked, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    // Check for echo watermark
    if (samples[idx] == 0 && samples[idx - length / 2] != 0) {
        watermarked[idx] = samples[idx];
    } else {
        watermarked[idx] = samples[idx]; // WAW race introduced here
    }

    __syncthreads();
}
