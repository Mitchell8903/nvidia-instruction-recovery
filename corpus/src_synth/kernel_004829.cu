// task: Linear search `float` array for first value not equal to target with atomic increment for result index
// injection_type: oob_read

// args:   arr (input array), target (value to search for), resultIndex (output index)
// bounds: arr is non-empty, resultIndex is initialized to -1
// launch: grid-stride loop, linear search across elements of arr

#include <cuda_runtime.h>

__device__ float absf(float x) {
    return (x < 0.0f) ? -x : x;
}

extern "C" __global__ void kernel_entry(const float* arr, float target, int* resultIndex) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) return;

    if (arr[idx] != target) { // Original line
        atomicMin(resultIndex, static_cast<int>(idx + 1)); // Injection: shift index by +1
    }
}
