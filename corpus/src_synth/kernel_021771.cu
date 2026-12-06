// task: Evaluate GP tree fitness using `__ldg` for input data.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* inputData - Input data array
// bounds: Grid size and block size are arbitrary, but grid size must be at least as large as the number of elements in inputData.
// launch: The kernel assumes that the global memory is properly padded to avoid bank conflicts.

__device__ float evalGPtree(float x) {
    // Example GP tree evaluation (simplified)
    return 2.0f * x + 3.0f;
}

extern "C" __global__ void kernel_entry(float* inputData, float* outputData, int numElements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= numElements) {
        return;
    }

    // Load data with __ldg for faster access
    float data = __ldg(&inputData[idx]);

    // Remove the syncthreads() to introduce a race condition
    // __syncthreads();

    // Evaluate GP tree and store result
    outputData[idx] = evalGPtree(data);
}
