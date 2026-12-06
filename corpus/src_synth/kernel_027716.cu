// task: Run-Length Encode 16x16 block (diagonal scan, int16 to shared buffer)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input data in global memory, out: output data in global memory
// bounds: input is 16x16 block, out must be able to hold at most 256 elements (max run length * max value)
// launch: gridDim.x = gridDim.y = 1, blockDim.x = blockDim.y = 16

__device__ __forceinline__ int16_t min(int16_t a, int16_t b) {
    return (a < b) ? a : b;
}

extern "C" __global__ void kernel_entry(int16_t *input, int16_t *out) {
    const int16_t blockWidth = 16;
    const int16_t blockHeight = 16;

    __shared__ int16_t sharedBuffer[2 * blockWidth];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < blockWidth * blockHeight) {
        sharedBuffer[threadIdx.x] = input[idx];
        sharedBuffer[blockWidth + threadIdx.x] = input[idx + blockWidth];
    }

    __syncthreads();

    if (threadIdx.x < blockWidth - 1) {
        int currentVal = sharedBuffer[threadIdx.x];
        int nextVal = sharedBuffer[threadIdx.x + 1];
        int runLength = 1;

        while (currentVal == nextVal && threadIdx.x + runLength < blockWidth - 1) {
            runLength++;
            nextVal = sharedBuffer[threadIdx.x + runLength];
        }

        // Remove the atomicAdd and replace with a plain write
        out[idx] = currentVal;
        out[idx + blockWidth / 2] = runLength; // Remove the if (threadIdx.x == 0) guard
    }
}
