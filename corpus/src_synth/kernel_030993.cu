// task: Kirchhoff Migration summation, single precision, 2D, gather-based
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input seismic data, size = gridWidth * gridHeight
//         offsets - gather offsets, size = numSamples * 2 (x, y)
//         weights - gather weights, size = numSamples
//         output - output migration result, size = gridWidth * gridHeight
// bounds: gridWidth > 0, gridHeight > 0, numSamples > 0
// launch: (gridWidth + blockSizeX - 1) / blockSizeX, (gridHeight + blockSizeY - 1) / blockSizeY, 1

__device__ float clamp(float value, float minVal, float maxVal) {
    return fmaxf(fminf(value, maxVal), minVal);
}

extern "C" __global__ void kernel_entry(const float* data, const int2* offsets, const float* weights, float* output, int gridWidth, int gridHeight, int numSamples) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridWidth || y >= gridHeight) {
        return;
    }

    float sum = 0.0f;

    for (int i = 0; i < numSamples; ++i) {
        const int2 offset = offsets[i];
        const int xOff = x + offset.x;
        const int yOff = y + offset.y;

        if (xOff >= 0 && xOff < gridWidth && yOff >= 0 && yOff < gridHeight) {
            sum += data[yOff * gridWidth + xOff] * weights[i];
        }
    }

    output[y * gridWidth + x + 1] = clamp(sum, -1.0f, 1.0f); // OOB WRITE
}
