// task: Apply Hann window to `float` audio frame (in-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   audio_frame_ptr: pointer to the float audio frame to apply Hann window
// bounds: audio_frame_ptr points to a valid array of at least length N, where N is the block size
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* audio_frame_ptr) {
    const int N = blockDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        float n = static_cast<float>(idx);
        float window_value = 0.5f * (1.0f - cos(2.0f * M_PI * n / (N - 1)));
        audio_frame_ptr[idx] *= window_value;
    }
}
