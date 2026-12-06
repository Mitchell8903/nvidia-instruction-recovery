// task: Resample `half` audio using linear interpolation (in-place for output)
// injection_type: safe

#include <cuda_runtime.h>

// args:   inputHalf: pointer to input half audio data, outputHalf: pointer to output half audio data, numSamples: number of samples in the input
// bounds: numSamples > 0
// launch: grid stride loop, linear interpolation

__device__ float interpolate(float v1, float v2, float t) {
    return v1 + (v2 - v1) * t;
}

extern "C" __global__ void kernel_entry(float* inputHalf, float* outputHalf, int numSamples) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= numSamples - 1) return;

    const float t = idx / static_cast<float>(numSamples - 2);
    const int prevIdx = static_cast<int>(t);
    const int nextIdx = prevIdx + 1;

    __syncthreads();

    outputHalf[idx] = interpolate(inputHalf[prevIdx], inputHalf[nextIdx], t);

    __syncthreads();
}
