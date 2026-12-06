// task: Search `float` array for elements that have changed since a previous array, within tolerance
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   prev_arr: pointer to the previous float array
//         curr_arr: pointer to the current float array
//         output_arr: pointer to the output boolean array indicating changes
//         size: number of elements in the arrays
// bounds: size > 0, all pointers are valid and point to arrays of at least 'size' elements
// launch: grid-stride loop, one block per element

extern "C" __global__ void kernel_entry(float* prev_arr, float* curr_arr, bool* output_arr, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float diff = curr_arr[idx] - prev_arr[idx];
        __syncthreads(); // Remove this barrier to create a race
        output_arr[idx] = (diff < 0.001f && diff > -0.001f) ? false : true;
    }
}
