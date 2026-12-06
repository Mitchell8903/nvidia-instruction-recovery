// task: Calculate SSD for 16x16 macroblock intra-prediction modes (float, using fma intrinsic)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   prevRow0: previous row data, prevRow1: previous row data, currRow: current row data, width: macroblock width
// bounds: width <= 16
// launch: gridDim.x * blockDim.x = width

extern "C" __global__ void kernel_entry(float* prevRow0, float* prevRow1, float* currRow, int width) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    __shared__ float sharedPrev[16];
    __shared__ float sharedCurr[16];

    // Load data into shared memory
    sharedPrev[threadIdx.x] = prevRow0[x];
    sharedCurr[threadIdx.x] = currRow[x];
    // Removed __syncthreads()

    // Calculate SSD for the current pixel
    float ssd = 0.0f;
    ssd += fma(sharedCurr[0], sharedCurr[0] - sharedPrev[15], 0.0f);
    ssd += fma(sharedCurr[1], sharedCurr[1] - sharedPrev[14], 0.0f);
    ssd += fma(sharedCurr[2], sharedCurr[2] - sharedPrev[13], 0.0f);
    ssd += fma(sharedCurr[3], sharedCurr[3] - sharedPrev[12], 0.0f);
    ssd += fma(sharedCurr[4], sharedCurr[4] - sharedPrev[11], 0.0f);
    ssd += fma(sharedCurr[5], sharedCurr[5] - sharedPrev[10], 0.0f);
    ssd += fma(sharedCurr[6], sharedCurr[6] - sharedPrev[9], 0.0f);
    ssd += fma(sharedCurr[7], sharedCurr[7] - sharedPrev[8], 0.0f);

    // Accumulate SSD
    ssd += fma(sharedCurr[8], sharedCurr[8] - sharedPrev[7], 0.0f);
    ssd += fma(sharedCurr[9], sharedCurr[9] - sharedPrev[6], 0.0f);
    ssd += fma(sharedCurr[10], sharedCurr[10] - sharedPrev[5], 0.0f);
    ssd += fma(sharedCurr[11], sharedCurr[11] - sharedPrev[4], 0.0f);
    ssd += fma(sharedCurr[12], sharedCurr[12] - sharedPrev[3], 0.0f);
    ssd += fma(sharedCurr[13], sharedCurr[13] - sharedPrev[2], 0.0f);
    ssd += fma(sharedCurr[14], sharedCurr[14] - sharedPrev[1], 0.0f);
    ssd += fma(sharedCurr[15], sharedCurr[15] - sharedPrev[0], 0.0f);

    // Write result back to global memory
    currRow[x] = ssd;
}
