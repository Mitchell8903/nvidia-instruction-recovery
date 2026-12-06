// task: Convert int32 to fixed-length char array (e.g., snprintf equivalent).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ void int_to_char(int value, char* output, int max_length) {
    if (max_length <= 0) return;
    
    int index = max_length - 1;
    output[index] = '\0';
    
    do {
        output[--index] = '0' + (value % 10);
        value /= 10;
    } while (value != 0 && index > 0);
    
    if (value != 0) {
        // Handle overflow by filling the remaining space with '9's
        for (; index > 0; --index) {
            output[index] = '9';
        }
    }
}

extern "C" __global__ void kernel_entry(const int* input, char** outputs, int max_length, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    // Remove this barrier to introduce a RAW race
    __syncthreads();

    int_to_char(input[idx], outputs[idx], max_length);
}
