// task: Generate a chirp signal (float, linear frequency increase)
// injection_type: safe

#include <cuda_runtime.h>

// args:   t_in: input time in samples, f_start: start frequency, f_end: end frequency, duration: total duration of signal
// bounds: t_in > 0, f_start < f_end
// launch: grid stride loop, 1 block per output sample

__device__ float linear_interpolate(float a, float b, float t) {
    return a + (b - a) * t;
}

extern "C" __global__ void kernel_entry(float* output, long long t_in, float f_start, float f_end, float duration) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_idx >= t_in) return;

    float t = static_cast<float>(global_idx);
    float frequency = linear_interpolate(f_start, f_end, t / duration);

    output[global_idx] = sinf(2.0f * M_PI * frequency * t / duration);
}
