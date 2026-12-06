// task: Search `float` array for first non-zero element in a block-local segment
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr - input float array; n - number of elements in arr
// bounds: 0 <= i < n
// launch: block size should divide evenly into n

extern "C" __global__ void kernel_entry(float* arr, int n) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int stride = blockDim.x;

    // Block-local segment start and end indices
    int segStart = bid * stride + tid;
    int segEnd = min(segStart + stride, n);

    float result = 0.0f;
    bool foundNonZero = false;

    for (int i = segStart; i < segEnd && !foundNonZero; ++i) {
        if (arr[i] != 0.0f) {
            result = arr[i];
            foundNonZero = true;
        }
    }

    __shared__ float sharedResult[256];
    sharedResult[tid] = result;
    // Removed the synchronization barrier here to introduce a WAR race
    // __syncthreads();

    for (int s = stride / 2; s > 0; s >>= 1) {
        if (tid < s && !foundNonZero) {
            if (sharedResult[tid + s] != 0.0f) {
                sharedResult[tid] = sharedResult[tid + s];
                foundNonZero = true;
            }
        }
        __syncthreads();
    }

    if (tid == 0 && foundNonZero) {
        arr[bid * stride] = sharedResult[0];
    }
}
