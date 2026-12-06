// task: Check if an (int, float) tuple is a member of a sorted array of tuples.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   key - int, value - float to search for in the array of tuples (int, float)
// bounds: arr must be sorted by key; arrSize > 0; key and value are within valid ranges for their types
// launch: any valid grid/block size

extern "C" __global__ void kernel_entry(int* arrKeys, float* arrValues, int arrSize, int key, float value) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= arrSize) return;

    // Bounds check for array access
    if (arrKeys[idx] == key && arrValues[idx] == value) {
        // Found the tuple
        __syncthreads();
        // Introduce WAW race by replacing atomicAdd with a plain non-atomic write
        int* flag = new int; // Allocate memory on device for simplicity
        *flag = 1; // Plain non-atomic write instead of atomicAdd
        delete flag; // Free memory on device
    }
}
