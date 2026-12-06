// task: Compute phase spectrum from 512-point float FFT output
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   fft_output - pointer to input 512-point complex FFT output
// bounds: fft_output is at least 512 points long, aligned on a 32-byte boundary
// launch: grid stride loop, 1 block of 512 threads

__device__ float2 compute_phase(float2 complex_num) {
    return make_float2(atan2f(complex_num.y, complex_num.x), 0.0f);
}

extern "C" __global__ void kernel_entry(float2* fft_output, float* phase_spectrum) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 512) {
        phase_spectrum[idx] = compute_phase(fft_output[idx]).x;
    }
}
