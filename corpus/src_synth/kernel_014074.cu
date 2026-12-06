// task: Float 1D Flanger Effect (varying delay line)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* input: Input audio buffer [in], float* output: Output audio buffer [out], int length: Length of the audio buffer [in], float flangerDepth: Depth of the flanger effect [in], float flangerSpeed: Speed of the flanger effect [in]
// bounds: length > 0, flangerDepth >= 0, flangerSpeed > 0
// launch: grid-stride loop, linear memory access, no branching

__device__ float interpolate(float a, float b, float t) {
    return a * (1.0f - t) + b * t;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int length, float flangerDepth, float flangerSpeed) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        float delay = flangerDepth * sin(2.0f * 3.141592653589793f * flangerSpeed * idx / length);
        int delayIdx = (int)(idx - delay);
        if (delayIdx >= 0 && delayIdx < length) {
            output[idx] = interpolate(input[delayIdx], input[(delayIdx + 1) % length], delay - delayIdx);
        } else {
            output[idx] = 0.0f;
        }
    }
}
