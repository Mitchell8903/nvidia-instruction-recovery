// task: Detect and remove isolated or out-of-bounds particles (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input/output array of particles
// bounds: 0 <= data[i] < size
// launch: size is a power of two
extern "C" __global__ void kernel_entry(int* data, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int particle = data[idx];
    int count = 0;
    for (int i = -1; i <= 2; ++i) { // Shift index by +1
        int neighbor = __umul24(particle, size) + __umul24(i, blockDim.x);
        if (neighbor >= 0 && neighbor < size) {
            __syncthreads();
            count += data[neighbor] == particle;
            __syncthreads();
        }
    }

    if (count <= 1) data[idx] = -1; // Mark isolated or out-of-bounds particles
}
