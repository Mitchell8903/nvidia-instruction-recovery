// task: Validate basic JSON object structure (matching braces, commas) for one document.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   json_data: pointer to JSON document data, len: length of JSON document data
// bounds: json_data must be a valid pointer, len must be the actual length of the document
// launch: grid and block sizes can vary; ensure thread indices are within bounds

extern "C" __global__ void kernel_entry(char* json_data, int len) {
    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= len) return;

    char current_char = json_data[tid];
    bool in_string = false;
    for (long long i = tid; i < len - 1; ++i) {
        char next_char = json_data[i + 1];
        if (current_char == '"' && !in_string) {
            in_string = true;
        } else if (current_char == '"' && in_string) {
            in_string = false;
        }
        if ((current_char == '{' || current_char == '}') && !in_string) {
            // Mismatched braces or comma expected
            json_data[i + 1] = ',';
        }
        current_char = next_char;
    }

    __syncthreads();
}
