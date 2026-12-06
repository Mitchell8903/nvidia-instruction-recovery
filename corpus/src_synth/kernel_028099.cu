// task: Automatic gain control (AGC) for `float` audio (dynamic range compression)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input:  input audio data array
//         output: output audio data array
//         size:   number of elements in input and output arrays
// bounds: input and output arrays are of equal length, at least size elements each
// launch: grid-stride loop over the elements

__device__ float find_max(float* arr, int size) {
    float max_val = arr[0];
    for (int i = 1; i < size; ++i) {
        if (arr[i] > max_val) {
            max_val = arr[i];
        }
    }
    return max_val;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) {
        return;
    }

    // Find maximum absolute value in the array
    float max_val = find_max(input, size);

    // Apply automatic gain control
    output[idx] = input[idx] / max_val;

    __syncthreads();

    // Introduce WAW data race
    if (idx == 0) {
        max_val = -1.0f;
    }
}
