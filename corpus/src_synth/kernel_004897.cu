// task: Ternary search `float` array for minimum in a block-local segment
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   arr - float array to search
// bounds: arr is not empty, arr size multiple of blockDim.x
// launch: 1 block per segment, 1 thread per element
extern "C" __global__ void kernel_entry(float* arr) {
    const int idx = threadIdx.x;
    __shared__ float s_min;

    // Load data into shared memory
    s_min = arr[idx];
    // Remove the sync here to introduce the race

    // Ternary search for minimum in the block
    while (idx < blockDim.x / 3) {
        if (s_min > arr[idx + blockDim.x / 3]) {
            s_min = arr[idx + blockDim.x / 3];
        }
        if (s_min > arr[idx + 2 * blockDim.x / 3]) {
            s_min = arr[idx + 2 * blockDim.x / 3];
        }
    }

    // Reduce the shared memory to find the minimum
    if (idx == 0) {
        while (blockDim.x > 1) {
            s_min = fminf(s_min, s_min + blockDim.x);
            __syncthreads();
        }
        arr[0] = s_min;
    }
}
