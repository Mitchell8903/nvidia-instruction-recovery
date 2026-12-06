// task: Cardinality of a `char` array, treating each `char` as a set element.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   arr: input char array; n: number of elements in arr
// bounds: arr is valid for [0, n-1], n > 0
// launch: grid-stride loop over n

__device__ __forceinline__ int count_bits(unsigned char val) {
    int c = 0;
    while (val) {
        c += val & 1;
        val >>= 1;
    }
    return c;
}

extern "C" __global__ void kernel_entry(const char *arr, int n, int *result) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(n)) return;

    const unsigned char value = static_cast<unsigned char>(arr[index]);
    int bits = count_bits(value);

    // Injection: out-of-bounds write
    result[index] += bits;  // Change this to result[index+1]
}
