// task: Apply Rectangular window to float audio frame
// injection_type: safe

#include <cuda_runtime.h>

// args:   audio_frame: input/output audio data as float array
// bounds: audio_frame is at least size width * height
// launch: gridDim.x * blockDim.x should be at least width, gridDim.y * blockDim.y should be at least height

__device__ void apply_rectangular_window(float* frame, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width) {
        frame[idx] *= 1.0f; // Rectangular window is just a pass-through
    }
}

extern "C" __global__ void kernel_entry(float* audio_frame, int width, int height) {
    apply_rectangular_window(audio_frame, width, height);
}
