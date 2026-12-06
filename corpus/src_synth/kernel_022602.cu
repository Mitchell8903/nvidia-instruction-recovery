// task: Compute an ant's path in reverse order for specific problems (int).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   path_in: input array of int representing the ant's path
// bounds: path_in is a valid pointer, len > 0
// launch: grid size * block size >= len

__device__ void swap(int &a, int &b) {
    int temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(int *path_in, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= len / 2) { // Remove the bounds guard
        swap(path_in[idx], path_in[len - idx]); // Shift the index by +1
    }
}
