// task: Apply box constraints to joint positions (clamp values, float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   positions: pointer to joint positions (float), numJoints: number of joints, lowerBound: float, upperBound: float
// bounds: positions is valid for 0 <= idx < numJoints
// launch: grid size = ceil(numJoints / blockDim.x), block size = any

__device__ void clamp(float& value, float lowerBound, float upperBound) {
    if (value < lowerBound) value = lowerBound;
    else if (value > upperBound) value = upperBound;
}

extern "C" __global__ void kernel_entry(float* positions, int numJoints, float lowerBound, float upperBound) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 0 && idx < numJoints) {
        clamp(positions[idx], lowerBound, upperBound);
    }
}
