// task: CEM generate random sine wave (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float *output, int count - Output buffer and number of points to generate
// bounds: count > 0
// launch: grid-stride loop over output array

__device__ float sine_wave(float t) {
    return sinf(t);
}

extern "C" __global__ void kernel_entry(float *output, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= count) {  // Injection: change < to <=
        float t = static_cast<float>(idx);
        output[idx] = sine_wave(t);
    }
}
