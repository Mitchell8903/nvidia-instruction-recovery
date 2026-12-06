// task: Deduplicate float vectors using a hash table on their string representation.
// injection_type: safe

#include <cuda_runtime.h>

// args:   void* input: Input array of float vectors, char* output: Output array to store unique vectors, int* count: Output count of unique vectors
// bounds: None
// launch: Grid-stride loop, no dynamic allocation
extern "C" __global__ void kernel_entry(float* input, char* output, int* count) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= *count) return;

    float vector[4];
    for (int i = 0; i < 4; ++i) {
        vector[i] = input[idx * 4 + i];
    }

    int output_idx = atomicAdd(count, 1);
    char* output_vec = output + output_idx * 16;
    for (int i = 0; i < 4; ++i) {
        output_vec[i * 4] = static_cast<char>(vector[i]);
    }
}
