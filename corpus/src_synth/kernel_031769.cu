// task: Renewable energy output smoothing (battery dispatch, float)
// injection_type: safe

// args:   timeStep: int - Time step index
// bounds: 0 <= timeStep < numTimeSteps
// launch: 1 block with numTimeSteps threads

#include <cuda_runtime.h>

__device__ float smooth(float value, float prevValue, float alpha) {
    return alpha * value + (1.0f - alpha) * prevValue;
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int numTimeSteps, float alpha) {
    int timeStep = blockIdx.x;

    if (timeStep < numTimeSteps) {
        float currentValue = input[timeStep];
        float prevValue = (timeStep == 0) ? currentValue : output[timeStep - 1];
        output[timeStep] = smooth(currentValue, prevValue, alpha);
    }
}
