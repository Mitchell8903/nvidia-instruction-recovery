// task: Additive synthesis with dynamically changing partials (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   freq - input frequencies of partials (float), nFreq - number of frequencies, amp - amplitudes of partials (float), nAmp - number of amplitudes, out - output buffer (float)
// bounds: freq and amp arrays are of equal length
// launch: gridDim.x * blockDim.x >= nFreq

extern "C" __global__ void kernel_entry(const float* freq, const float* amp, int nFreq, float* out) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < nFreq) {
        out[tid] = 0.0f;
        for (int i = 0; i <= nFreq; ++i) { // Change this line to introduce out-of-bounds write
            out[tid] += amp[i] * sin(2 * M_PI * freq[i] * tid);
        }
    }
}
