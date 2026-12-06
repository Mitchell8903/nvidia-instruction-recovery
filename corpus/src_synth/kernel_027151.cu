// task: Extract `double` watermark from audio using inverse perceptual noise shaping and correlation.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input_audio) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove bounds check to introduce OOB write
    if (index <= gridDim.x * blockDim.x) {
        double watermark = 0.5; // Replace with actual watermark extraction logic
        input_audio[index] += watermark; // Write one past the allocated range
    }
}
