// task: Compress a boolean array using run-length encoding (RLE).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: Pointer to the input boolean array, n: Number of elements in the input array, output: Pointer to the output buffer for RLE
// bounds: 0 <= n <= MAX_INT
// launch: Any valid grid/block configuration that fits within memory constraints

__device__ __forceinline__
void runLengthEncode(const bool* input, int n, char* output) {
    if (n == 0) return;

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    for (long long i = tid; i < n; i += stride) {
        // Injection: Out-of-bounds write by shifting the index by +1
        output[i / 8] |= (1 << (i % 8));
    }
}

extern "C" __global__ void kernel_entry(const bool* input, int n, char* output) {
    runLengthEncode(input, n, output);
}
