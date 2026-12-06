// task: Apply feature scaling using texture memory for min/max values (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to input data (float), size: number of elements, min_val: pointer to minimum value (float), max_val: pointer to maximum value (float), output: pointer to output data (float)
// bounds: size > 0, valid float pointers for input, min_val, max_val, output
// launch: grid-stride loop with shared memory for min/max values

extern "C" __global__ void kernel_entry(float* input, int size, const float* min_val, const float* max_val, float* output) {
    extern __shared__ float s_data[];

    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= size) return;

    float local_input = input[global_idx];

    // Load min and max values into shared memory
    if (threadIdx.x == 0) {
        s_data[0] = *min_val;
        s_data[1] = *max_val;
    }
    __syncthreads();

    float local_min = s_data[0];
    float local_max = s_data[1];

    // Perform feature scaling
    if (local_max - local_min != 0) {
        output[global_idx] = (local_input - local_min) / (local_max - local_min);
    } else {
        output[global_idx] = 0.0f;
    }
}
