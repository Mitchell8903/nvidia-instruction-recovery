// task: Union of two int arrays, where the output is a compact bitmask if range allows.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr1 - input array 1, arr2 - input array 2, out - output bitmask, size - size of arrays
// bounds: arr1 and arr2 must be non-null pointers to arrays of size elements, out must be a valid pointer to an int
// launch: gridDim.x * blockDim.x >= size

__device__ __forceinline__ bool is_valid_index(int index, int size) {
    return index >= 0 && index < size;
}

extern "C" __global__ void kernel_entry(const int* arr1, const int* arr2, int* out, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (!is_valid_index(idx, size)) return;

    bool is_set = false;
    for (int i = 0; i < size; ++i) {
        // Remove the __syncthreads() to allow race
        is_set |= arr1[i] == arr2[idx] || arr2[i] == arr1[idx];
    }
    out[idx / 32] |= is_set << (idx % 32);
}
