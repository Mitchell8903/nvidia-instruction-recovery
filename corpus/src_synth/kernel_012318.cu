// task: Cardinality of an int array, outputting unique elements and their frequency.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   arr - input int array, n - number of elements in arr, out - output array of unique elements and their frequencies
// bounds: 0 <= i < n implies arr[i] is valid
// launch: grid-stride loop with block size at least 256

__device__ __forceinline__ bool contains(const int* arr, long long n, int value) {
    for (long long i = 0; i < n; ++i) {
        if (arr[i] == value) return true;
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* arr, long long n, int* out, long long m) {
    const long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n) return;

    bool is_unique = true;
    for (long long i = 0; i < tid; ++i) {
        if (arr[i] == arr[tid]) {
            is_unique = false;
            break;
        }
    }

    if (is_unique && tid + m <= n && !contains(out, m, arr[tid])) { // Out-of-bounds read here
        out[tid + m] = arr[tid];
    }
}
