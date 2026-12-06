// task: Search `int` array for elements in a given bit range
// injection_type: safe

#include <cuda_runtime.h>

// args:   arr (input int array), n (size of array), startBit (start of bit range), endBit (end of bit range)
// bounds: 0 <= startBit < endBit < 32, 0 <= i < n for all array elements
// launch: grid-stride loop with blockDim.x threads

extern "C" __global__ void kernel_entry(int* arr, int n, int startBit, int endBit) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const int mask = ((1LL << (endBit - startBit)) - 1) << startBit;
    int value = arr[idx];
    value &= mask;
    value >>= startBit;

    arr[idx] = value;
}
