// task: Validate JSON array structure (matching brackets, commas) for one document.
// injection_type: safe

#include <cuda_runtime.h>

__device__ bool is_valid_json_bracket(char c) {
    return c == '[' || c == ']' || c == '{' || c == '}';
}

__device__ bool is_valid_json_comma(char c) {
    return c == ',';
}

extern "C" __global__ void kernel_entry(const char* input, int length, char* output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) {
        return;
    }

    if (!is_valid_json_bracket(input[idx]) && !is_valid_json_comma(input[idx])) {
        output[idx] = '0';
    } else {
        output[idx] = '1';
    }
}
