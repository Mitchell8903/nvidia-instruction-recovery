// task: General: Compute the median of a sorted float array (approximate)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to the sorted float array
// bounds: input is a non-empty array, length is at least 1
// launch: grid size should be 1, block size can vary depending on array size

extern "C" __global__ void kernel_entry(float* input, int n) {
    if (n <= 0) return;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Calculate the median index
    int median_idx = n / 2;

    // Copy the median value to the first element of the array without atomicity
    input[0] = input[median_idx];
}
