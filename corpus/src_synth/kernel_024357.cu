// task: Linear 1D interpolation with data stored in `__managed__` memory (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x - query point, data - input data array, size - number of elements in data
// bounds: x is within the range of data indices (0 <= x < size)
// launch: grid stride loop with block size 256

extern "C" __global__ void kernel_entry(float x, float* data, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    __shared__ float sharedData[2];
    sharedData[0] = 0.0f;
    sharedData[1] = 0.0f;
    __syncthreads();

    const int leftIdx = idx - 1;
    const int rightIdx = idx;

    if (leftIdx >= 0) {
        sharedData[0] = data[leftIdx];
    }
    if (rightIdx < size) {
        sharedData[1] = data[rightIdx];
    }
    __syncthreads();

    float result = 0.0f;
    if (leftIdx >= 0 && rightIdx < size) {
        const float dx = rightIdx - leftIdx;
        const float t = (x - leftIdx) / dx;
        result = sharedData[0] * (1.0f - t) + sharedData[1] * t;
    }

    if (threadIdx.x % 2 == 0) {
        __syncthreads(); // Divergent barrier
    }
    data[idx] = result;
}
