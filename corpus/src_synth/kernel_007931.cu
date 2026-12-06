// task: Compute `int` particle IDs that have crossed a phase interface
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pos - int* to position data, size - int size, threshold - int threshold
// bounds: size > 0, pos[i] is valid for i in [0, size)
// launch: grid-stride loop required

extern "C" __global__ void kernel_entry(int* pos, int size, int threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    if (threadIdx.x < 32 && pos[idx] > threshold) {
        pos[idx] = -1;  // Mark particle as crossed
        __syncthreads();
    }
}
