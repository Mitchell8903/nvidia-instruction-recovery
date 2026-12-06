// task: Search `int` array for first element that forms a specific pattern across `N` elements
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A pointer to the int array, N the number of elements in the array, target the value to search for, stride the distance between pattern starts
// bounds: A must be valid on the device with at least N elements, N must be positive
// launch: grid-stride loop, block size <= N

__device__ int find_pattern(const int* A, int N, int target, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N - stride + 1) return -1; // Not enough elements left for a pattern starting at idx
    
    for (int i = 0; i < stride; ++i) {
        if (A[idx + i] != target) return -1; // Element does not match the target
    }
    
    return idx; // Pattern found, return starting index
}

extern "C" __global__ void kernel_entry(const int* A, int N, int target, int stride, int* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return; // Bounds check
    
    int pattern_start = find_pattern(A + idx, N - idx, target, stride);
    if (pattern_start != -1) {
        atomicMin(result, idx + pattern_start); // Atomic update to store the first found index
    }
}
