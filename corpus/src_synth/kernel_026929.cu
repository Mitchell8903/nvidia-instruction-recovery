// task: Compute 1D FFT for `float` audio segments and embed watermark additively.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   audio_data - input audio data, len_audio - length of audio data, watermark - input watermark data, len_watermark - length of watermark data, output - output audio with embedded watermark
// bounds: len_audio and len_watermark are positive integers, audio_data and watermark arrays have at least len_audio elements each, output array has at least len_audio elements
// launch: grid stride loop over len_audio, block size must be 1

extern "C" __global__ void kernel_entry(float* audio_data, int len_audio, float* watermark, int len_watermark, float* output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= len_audio) { // Injected out-of-bounds write by changing '<' to '<='
        output[idx] = audio_data[idx] + (idx < len_watermark ? watermark[idx] : 0.0f);
    }
}
