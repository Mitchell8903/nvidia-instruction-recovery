// task: Sort `float` array containing only a few unique values efficiently
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   arr - input float array to sort; size - number of elements in arr
// bounds: arr is not empty, size > 0
// launch: grid-stride loop, one block per element

__device__ void swap(float& a, float& b) {
    float temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(float* arr, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    for (int i = idx; i < size - 1; ++i) {
        if (arr[i] > arr[i + 1]) {
            // Injected WAW data race: non-atomic write instead of atomic operation
            arr[i + 1] = arr[i]; // Non-atomic write to the same address
            arr[i] = arr[i + 1]; // Non-atomic write to the same address
        }
    }

    __syncthreads();
}
