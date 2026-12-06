// task: Search `int` array for elements that have changed since a previous array (delta search)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   arr1: current array, arr2: previous array, out: output array, len: length of arrays
// bounds: 0 <= i < len for all accesses
// launch: grid-stride loop; threads-per-block = min(len, 256); blocks-per-grid = (len + 255) / 256

extern "C" __global__ void kernel_entry(const int* arr1, const int* arr2, int* out, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= len) { // Vulnerability: out-of-bounds write
        out[idx] = arr1[idx] - arr2[idx];
    }
}
