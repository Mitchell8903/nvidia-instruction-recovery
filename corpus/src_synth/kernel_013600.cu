// task: Dynamic PET MLEM forward projection, float, 4D (time series) volume
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* inputVolume, int4 inputDims,
    float* projectionData, int2 projectionDims,
    float* weights, int2 weightDims,
    float* outputProjection, int2 outputDims) {

    long long tx = blockIdx.x * blockDim.x + threadIdx.x;
    long long ty = blockIdx.y * blockDim.y + threadIdx.y;

    if (tx >= outputDims.x || ty >= outputDims.y) return;

    float sum = 0.0f;
    for (int t = 0; t <= inputDims.w; ++t) { // Out-of-bounds read introduced here
        int4 inputIndex = {tx, ty, 0, t};
        float inputValue = inputVolume[inputIndex.w * inputDims.z * inputDims.y * inputDims.x +
                                       inputIndex.z * inputDims.y * inputDims.x +
                                       inputIndex.y * inputDims.x + inputIndex.x];

        int2 weightIndex = {t % weightDims.x, t / weightDims.x};
        float weightValue = weights[weightIndex.y * weightDims.x + weightIndex.x];

        sum += inputValue * weightValue;
    }

    outputProjection[ty * outputDims.x + tx] = sum;
}
