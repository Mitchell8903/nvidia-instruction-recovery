// task: Select int32 keys from dictionary-encoded column based on dictionary value.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_keys: char* - pointer to input keys in dictionary encoding
//         dictionary_values: char* - pointer to dictionary values
//         output_keys: int* - pointer to output keys
//         dict_size: int - size of the dictionary
// bounds: input_keys and dictionary_values are properly aligned
// launch: grid-stride loop over input_keys, each thread processes one key

__device__ inline bool is_valid_char(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

extern "C" __global__ void kernel_entry(const char* input_keys, const char* dictionary_values, int* output_keys, int dict_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        char key = input_keys[idx];
        bool found = false;
        for (int i = 0; !found && i < dict_size; ++i) {
            if (dictionary_values[i] == key) {
                output_keys[idx] = i;
                found = true;
            }
        }
        if (!found) {
            output_keys[idx] = -1; // or some error code
        }
    }
}
