// task: Binaural rendering with Head-Related Transfer Functions for dynamic source (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src[] - input audio signal, hrtf[][] - HRTF data, out[] - output signal
// bounds: srcSize > 0, numChannels > 0, hrtfSize > 0
// launch: grid stride loop with dynamic source size

extern "C" __global__ void kernel_entry(float* src, float** hrtf, float* out, int srcSize, int numChannels, int hrtfSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < srcSize) {
        float result = 0.0f;
        for (int ch = 0; ch < numChannels; ++ch) {
            if (threadIdx.x < hrtfSize) {  // Introduce divergence
                result += src[idx] * hrtf[ch][idx];
            }
        }
        out[idx] = result;
    }
}
