// task: Compute 3D semblance cube, single precision, gather-based
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: input data array, float*
//         output: output semblance cube, float*
//         offsetsX: x-axis offsets, int*
//         offsetsY: y-axis offsets, int*
//         offsetsZ: z-axis offsets, int*
// bounds: input is 3D array with dimensions [depth][rows][cols], depth > 0
// launch: grid stride loop over all elements in the output cube

__device__ float calculateSemblance(float* input, int* offsetsX, int* offsetsY, int* offsetsZ, int offsetIndex, int depth, int rows, int cols) {
    float sum = 0.0f;
    float weightSum = 0.0f;

    for (int d = -offsetsZ[offsetIndex]; d <= offsetsZ[offsetIndex]; ++d) {
        if (d + depth < 0 || d + depth >= depth) continue;
        for (int r = -offsetsY[offsetIndex]; r <= offsetsY[offsetIndex]; ++r) {
            if (r + rows < 0 || r + rows >= rows) continue;
            for (int c = -offsetsX[offsetIndex]; c <= offsetsX[offsetIndex]; ++c) {
                if (c + cols < 0 || c + cols >= cols) continue;
                sum += input[(d + depth) * rows * cols + (r + rows) * cols + (c + cols)] * input[(d + depth) * rows * cols + (r + rows) * cols];
                weightSum += input[(d + depth) * rows * cols + (r + rows) * cols + (c + cols)] * input[(d + depth) * rows * cols + (r + rows) * cols];
            }
        }
    }

    return sum / weightSum;
}

extern "C" __global__ void kernel_entry(float* output, float* input, int* offsetsX, int* offsetsY, int* offsetsZ, int numOffsets, int depth, int rows, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numOffsets) {
        calculateSemblance(input, offsetsX, offsetsY, offsetsZ, idx, depth, rows, cols);
        __syncthreads(); // Move the synchronization barrier here to race read with write
        output[idx] = calculateSemblance(input, offsetsX, offsetsY, offsetsZ, idx, depth, rows, cols);
    }
}
