// task: Warp-level general reduction (e.g., sum, max) using `__shfl_down_sync`, float32.
// injection_type: oob_write

// args:   <input array> input: float32 array to reduce
// bounds: input is not empty, input size is power of 2
// launch: threads per block = warp size (32)

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory if needed (not required for this simple example)
    float sum = input[idx];

    // Warp-level reduction
    for (int s = warpSize / 2; s > 0; s >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFF, sum, s);
    }

    // Write result for this thread to global memory
    if (tid == 0) {
        input[blockIdx.x + 1] = sum;  // OOB WRITE
    }
}
