// task: Determine `float` psychoacoustic mask for audio watermark embedding using shared memory FFT.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   samples - input audio samples (float), nSamples - number of samples (int)
// bounds: nSamples is a power of two, within [64, 1024]
// launch: grid stride loop, block size 256, shared memory 32 KB

__device__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

extern "C" __global__ void kernel_entry(const float* samples, float* mask, int nSamples) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nSamples) return;

    extern __shared__ float shared_fft[];
    float* fft_in = &shared_fft[0];
    float* fft_out = &shared_fft[nSamples];

    // Load data into shared memory
    int tid = threadIdx.x;
    int half_nSamples = nSamples / 2;
    if (tid < half_nSamples) {
        fft_in[tid] = samples[idx + tid * 2];
        fft_in[tid + half_nSamples] = samples[idx + tid * 2 + half_nSamples];
    }
    __syncthreads();

    // Perform FFT
    for (int s = 1; s < nSamples; s <<= 1) {
        int j = threadIdx.x & (s - 1);
        float w = fast_sigmoid(j * M_PI / s);
        if (tid >= s) {
            float t = fft_in[tid] - w * fft_in[tid - s];
            fft_out[tid] = fft_in[tid] + w * fft_in[tid - s];
            fft_out[tid - s] = t;
        }
        // Missing __syncthreads() here
        float* tmp = fft_in; fft_in = fft_out; fft_out = tmp;
    }

    // Store result
    if (tid < half_nSamples) {
        mask[idx + tid * 2] = abs(fft_in[tid]);
        mask[idx + tid * 2 + half_nSamples] = abs(fft_in[tid + half_nSamples]);
    }
}
