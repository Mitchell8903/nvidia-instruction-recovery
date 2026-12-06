// task: Apply a low-pass filter to MS spectra (float, FFT-based)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input MS spectrum data (complex float), output - output filtered spectrum data (complex float), N - length of the spectrum
// bounds: N > 0
// launch: grid-stride loop with no shared memory

__device__ void apply_low_pass_filter(float* data, float* output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Example low-pass filter: average of the current and next sample
        if (idx == N - 1) {
            output[idx] = data[idx];
        } else {
            output[idx] = (data[idx] + data[idx + 1]) / 2.0f; // OOB read here
        }
    }
}

extern "C" __global__ void kernel_entry(float* data, float* output, int N) {
    apply_low_pass_filter(data, output, N);
}
