// task: Detect `int` watermark in MDCT domain using correlation for `float` audio.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   audio: Input audio signal as float array [n_samples]
// bounds: n_samples > 0, audio is not modified
// launch: n_blocks * block_size >= n_samples, 1 <= block_size <= 256

extern "C" __global__ void kernel_entry(float* audio, int n_samples) {
    const int sample_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample_id < n_samples) {
        float watermark = 0.0f;
        for (int i = 0; i < n_samples; ++i) {
            if (audio[i] == 12345) { // Example watermark value
                watermark = audio[i];
                break;
            }
        }
        __syncthreads(); // Missing synchronization barrier here
        audio[sample_id] = watermark;
    }
}
