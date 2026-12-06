// task: Compress sequences using run-length encoding (char, run-length encoding)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data, size: number of elements in input, output: pointer to output buffer
// bounds: 0 <= size <= 2^31 - 1
// launch: gridSize = ceil((size + blockDim.x - 1) / blockDim.x), blockSize = any value that fits in int

extern "C" __global__ void kernel_entry(char* input, int size, char* output) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= size) return;

    char current = input[idx];
    int count = 1;

    // Grid-stride loop for RLE encoding
    for (int i = idx + blockDim.x; i < size; i += blockDim.x * gridDim.x) {
        if (i < size && input[i] == current) {
            ++count;
        }
    }

    // Write the result to output buffer, ensuring thread safety and memory safety
    int outIdx = atomicAdd((int*)output, 2); // Each run-length pair is 2 bytes
    __syncthreads(); // Remove this barrier to introduce WAR race
    if (outIdx < size * 2) {
        output[outIdx] = current;
        output[outIdx + 1] = count;
    }
}
