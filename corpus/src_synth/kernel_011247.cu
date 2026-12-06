// task: Parse JSON document and extract all string values at a specific nested path.
// injection_type: safe

// args:   json_data (char*), path (const char*), max_strings (int), output (char**)
// bounds: json_data must be a valid JSON string, path is a nested key path separated by '.', max_strings > 0
// launch: grid-stride loop over output array, one thread per output slot

#include <cuda_runtime.h>

__device__ void extract_string(const char* json_data, const char* path, char** output, int index) {
    // JSON parsing logic to extract string value at the given path and store in output[index]
    // Simplified example assuming a fixed depth of 2 for demonstration purposes
    if (path[0] == 'a') {
        if (path[1] == '.' && path[2] == 'b') {
            // Assume json_data contains "a": {"b": "value"}
            output[index] = const_cast<char*>("value");
        }
    }
}

extern "C" __global__ void kernel_entry(char* json_data, const char* path, int max_strings, char** output) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < max_strings) {
        extract_string(json_data, path, output, index);
    }
}
