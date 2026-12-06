// task: Linear search `int` array for first occurrence satisfying predicate `(value > target)`
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr[0:N-1] - input array of integers, N - size of the array, target - integer value to compare against
// bounds: 0 <= N <= 2^31 - 1
// launch: N must be divisible by blockDim.x

__device__ bool satisfiesPredicate(int value, int target) {
    return value > target;
}

extern "C" __global__ void kernel_entry(int* arr, int N, int target, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N && satisfiesPredicate(arr[idx], target)) { // Injected out-of-bounds read
        atomicMin(result, static_cast<int>(idx));
    }
}
