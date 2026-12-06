// task: Propagate legalization to neighboring faces in a shared memory buffer (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* buffer - input/output shared memory buffer of size N
// bounds: 0 <= i < N, where N is the number of elements in the buffer
// launch: gridDim.x * blockDim.x >= N

__device__ float calculateLegalization(float value) {
    // Placeholder for legalization logic
    return value; // No change in this example
}

extern "C" __global__ void kernel_entry(float* buffer, int N) {
    extern __shared__ float sharedBuffer[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    sharedBuffer[threadIdx.x] = buffer[idx];

    __syncthreads();

    if (threadIdx.x > 0 && threadIdx.x < N - 1) {
        sharedBuffer[threadIdx.x] = calculateLegalization(sharedBuffer[threadIdx.x]);
        sharedBuffer[threadIdx.x] += (sharedBuffer[threadIdx.x - 1] + sharedBuffer[threadIdx.x + 1]) / 2.0f;
    }

    __syncthreads();

    buffer[idx] = sharedBuffer[threadIdx.x];
}
