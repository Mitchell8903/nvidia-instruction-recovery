// task: Extract `float` minimum event time from a `block-local min-heap` in shared memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   times - input block-local min-heap of event times, n - number of events
// bounds: n > 0, times is aligned to warpSize
// launch: blockDim.x >= n, blockDim.x % warpSize == 0

extern "C" __global__ void kernel_entry(float* times, int n) {
    extern __shared__ float shared_times[];

    // Initialize shared memory with input values
    long long index = threadIdx.x;
    if (index < n) {
        shared_times[index] = times[index];
    } else {
        shared_times[index] = __float_as_int(1e38f); // Infinity for min-heap initialization
    }
    __syncthreads();

    // Perform grid-stride loop reduction to find the minimum value in the block
    long long stride = blockDim.x / 2;
    while (stride > 0) {
        if (index < stride) {
            shared_times[index] = fminf(shared_times[index], shared_times[index + stride]);
        }
        __syncthreads();
        stride >>= 1;
    }

    // Write the minimum value from thread 0 to global memory
    if (index == 0) {
        times[blockIdx.x * blockDim.x / warpSize] = shared_times[0];
        // Out-of-bounds write vulnerability
        times[blockIdx.x * blockDim.x / warpSize + 1] = -1.0f; // Writing into the element one past the allocated range
    }
}
