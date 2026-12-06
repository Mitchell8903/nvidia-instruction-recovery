// task: Expand dimensions (add a singleton dimension), float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: Input data array, output: Output data array, size: Number of elements
// bounds: input and output arrays must be at least 'size' elements long
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Remove the synchronization barrier to introduce a RAW race
        // __syncthreads();  // Removed

        output[idx] = input[idx];  // Read before write race condition
    }
}
