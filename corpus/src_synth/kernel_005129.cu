// task: Search `float` array for first element in a tree-like structure (e.g., heap property violated)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *array - input array of floats
// bounds: array is at least 1 element long, array indices are non-negative
// launch: grid-stride loop with block size of 256

extern "C" __global__ void kernel_entry(float *array) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= gridDim.x * blockDim.x) return;

    // Ensure the array index is within bounds
    if (index < 0 || index >= static_cast<int>(gridDim.x * blockDim.x)) {
        return;
    }

    // Grid-stride loop to find first element violating heap property
    for (; index < static_cast<int>(gridDim.x * blockDim.x); index += gridDim.x * blockDim.x) {
        int parent = (index - 1) / 2;
        if (array[index] > array[parent]) {
            // Found the first element violating heap property
            __syncthreads();
            array[parent] = array[index]; // Non-atomic write instead of atomicAdd
            break;
        }
    }

    // Store the result in shared memory or global memory as needed
}
