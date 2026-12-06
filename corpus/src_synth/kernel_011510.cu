// task: Dot product reduction of two 1D float vectors with `__ldg` for inputs
// injection_type: waw_data_race

// args:   vecA: input vector A, vecB: input vector B, result: output pointer
// bounds: vecA and vecB have at least numElements elements, result is writable
// launch: numBlocks * blockDim.x >= numElements

#include <cuda_runtime.h>

__device__ float dotProduct(float* a, float* b, long long index) {
    return __ldg(a + index) * __ldg(b + index);
}

extern "C" __global__ void kernel_entry(float* vecA, float* vecB, float* result, int numElements) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= numElements) return;

    float partialSum = dotProduct(vecA, vecB, index);
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            partialSum += __ldg(result + index - stride);
        }
        __syncthreads();
    }

    // Inject WAW data race by removing the conditional check
    result[index] = partialSum;
}
