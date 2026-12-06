// task: Generate uniform floats into a circular buffer in shared memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* output - pointer to shared memory buffer
// bounds: output must be large enough for the buffer size (N)
// launch: gridDim.x * blockDim.x should match N

extern "C" __global__ void kernel_entry(float* output, int index) {
    const int N = blockDim.x;
    int tid = threadIdx.x;

    // Initialize shared memory
    float local_value = static_cast<float>(index + tid);
    output[tid] = local_value;

    __syncthreads();

    // Ensure bounds are checked for circular buffer access
    int write_index = (tid + index) % N;
    if (write_index <= N) {  // Injection: remove this check
        output[write_index] = local_value;  // Injection: shift index by +1
    }
}
