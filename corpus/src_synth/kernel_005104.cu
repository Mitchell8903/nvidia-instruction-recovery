// task: Search `int` array for an element in a fixed-size ring buffer using atomic CAS
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr - input int array to search
//         size - size of the array
//         key - value to search for
// bounds: 0 <= size <= 1024
// launch: grid-stride loop, block size up to 512

extern "C" __global__ void kernel_entry(int* arr, int size, int key) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int local_idx = idx;
    while (true) {
        int current_value = atomicCAS(&arr[local_idx % size], key, key);
        if (current_value == key) break;
        if (threadIdx.x < 256) __syncthreads();
    }
}
