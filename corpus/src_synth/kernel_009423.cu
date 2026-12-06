// task: Identify tandem repeat regions using a simple exact match heuristic.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: char*, [input size] bytes, pattern_size: int, output_flag: char*
// bounds: input_size > 0, pattern_size > 0, input_size >= pattern_size
// launch: grid-stride loop; one block per row

__device__ bool is_tandem_repeat(const char* data, long long start, int pattern_size) {
    for (int i = 0; i < pattern_size; ++i) {
        if (data[start + i] != data[start + pattern_size + i]) { // Change to <= to introduce OOB read
            return false;
        }
    }
    return true;
}

extern "C" __global__ void kernel_entry(const char* input_data, long long input_size, int pattern_size, char* output_flag) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (global_idx < input_size - 2 * pattern_size) {
        bool is_repeat = is_tandem_repeat(input_data, global_idx, pattern_size);
        output_flag[global_idx] = is_repeat ? '1' : '0';
    }
}
