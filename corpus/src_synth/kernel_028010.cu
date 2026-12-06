// task: Stereo delay with `__ldg` for delay line read (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   inputSignal[gridDim.x * blockDim.x]: input signal buffer, each element is a float
// bounds: inputSignal is at least gridDim.x * blockDim.x elements long
// launch: launch with at least as many threads as there are elements in the inputSignal
extern "C" __global__ void kernel_entry(float* outputSignal, const float* inputSignal) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Apply stereo delay with texture cache optimization using __ldg
    long long delay = 40; // Delay in samples, adjust as needed
    float delayedSample = __ldg(&inputSignal[idx - delay]);
    outputSignal[idx] = delayedSample; // Remove __syncthreads() here to introduce WAR race
}
