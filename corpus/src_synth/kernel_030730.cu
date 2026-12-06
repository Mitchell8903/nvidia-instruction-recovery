// task: Convolution 1D direct method for impulse response (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input array, size: length of input array, impulse: pointer to impulse array, impulse_size: length of impulse array, output: pointer to output array
// bounds: input_size >= 0, impulse_size >= 0
// launch: grid stride loop, no shared memory

extern "C" __global__ void kernel_entry(const float* input, int size, const float* impulse, int impulse_size, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        for (int j = 0; j < impulse_size && idx - j >= 0; ++j) { // Removed __syncthreads()
            output[idx] += input[idx - j] * impulse[j];
        }
        output[idx] = 0.0f; // Moved __syncthreads() here
    }
}
