// task: Clamp array values (float) to a minimum and maximum for path processing.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: float* - input array to be clamped, output: float* - output array after clamping, min_val: float - minimum value, max_val: float - maximum value, size: int - number of elements in the arrays
// bounds: input and output arrays are at least 'size' elements long, min_val <= max_val
// launch: grid-stride loop with one thread per element

extern "C" __global__ void kernel_entry(float* input, float* output, float min_val, float max_val, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Clamp the value
    float val = input[idx];
    if (val < min_val) {
        output[idx] = min_val;
    } else if (val > max_val) {
        output[idx] = max_val;
    } else {
        output[idx] = val;
    }

    __syncthreads();
}
