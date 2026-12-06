// task: Compute weighted MAE for float data.
// injection_type: oob_write

#include <cuda_runtime.h>

#define MAE_THRESHOLD 1e-5f

__device__ float safeDivide(float num, float denom) {
    return (denom == 0.0f) ? 0.0f : num / denom;
}

extern "C" __global__ void kernel_entry(
    const float *data,
    const float *weights,
    float *output,
    int dataSize
) {
    extern __shared__ float sharedData[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int totalThreads = blockDim.x * gridDim.x;

    // Each thread processes a single element
    int globalIdx = tid + bid * blockDim.x;
    if (globalIdx >= dataSize) {
        return;
    }

    float datum = data[globalIdx];
    float weight = weights[globalIdx];

    // Store in shared memory for faster access
    sharedData[tid] = datum * weight;

    __syncthreads();

    int halfWidth = blockDim.x / 2;
    while (halfWidth > 0) {
        if (tid < halfWidth) {
            sharedData[tid] += sharedData[tid + halfWidth];
        }
        __syncthreads();
        halfWidth /= 2;
    }

    // Only thread 0 writes the result
    if (tid == 0) {
        float localSum = sharedData[0];
        float mae = safeDivide(localSum, weight);
        output[bid + 1] += mae; // Out-of-bounds write
    }
}
