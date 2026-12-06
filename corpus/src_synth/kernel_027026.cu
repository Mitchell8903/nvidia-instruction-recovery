// task: Encode `int` binary watermark using a simple repetition code (3x) before embedding.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ int repeat_int(int value) {
    return value * 3;
}

extern "C" __global__ void kernel_entry(
    char* __restrict__ output,
    const char* __restrict__ input,
    size_t length
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= length) { // Changed '<' to '<='
        int value = static_cast<int>(input[idx]); // Shifted index by +1
        int repeated_value = repeat_int(value);
        output[idx] = static_cast<char>(repeated_value);
    }
}
