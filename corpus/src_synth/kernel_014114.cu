// task: Float 1D Chebyshev filter (Type I, low-pass)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input array of floats; out: output array of floats; n: size of arrays; cutoff: cutoff frequency; fs: sampling frequency
// bounds: n > 0, cutoff >= 0, cutoff <= 0.5 * fs
// launch: grid stride loop with block size 256

extern "C" __global__ void kernel_entry(float* in, float* out, int n, float cutoff, float fs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        float x = 2.0f * M_PI * cutoff / fs * idx / n;
        float result = 0.0f;
        
        for (int k = -8; k <= 8; ++k) {
            float term = cos(k * x);
            if (term != 0.0f) {
                result += sin((k + 1) * idx / n * M_PI * cutoff / fs) / term;
            }
        }
        
        out[idx] = result * sin(idx * M_PI * cutoff / fs) / (idx * M_PI);
    }
}
