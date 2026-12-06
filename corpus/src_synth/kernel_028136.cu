// task: Pre-emphasis with output written to L2 cache hint memory for float frame
// injection_type: safe

#include <cuda_runtime.h>

// args:   in (input audio buffer), out (output audio buffer), len (length of the audio buffer)
// bounds: len > 0
// launch: grid stride loop; block size <= len

extern "C" __global__ void kernel_entry(float* in, float* out, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    float pre_emphasis = 0.97f;
    float prev_sample = idx > 0 ? in[idx - 1] : 0.0f;
    out[idx] = in[idx] - pre_emphasis * prev_sample;
}
