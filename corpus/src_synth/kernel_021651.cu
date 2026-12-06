// task: Perform shared memory based N-way tournament selection for floats.
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input array of float values
// bounds: size of data is a power of 2, at least 2
// launch: gridDim.x = ceil(size / 512), blockDim.x = min(512, size)
extern "C" __global__ void kernel_entry(float* data) {
    extern __shared__ float s_data[];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (idx < gridDim.x * blockDim.x) {
        s_data[tid] = data[idx];
    }
    __syncthreads();

    // Perform N-way tournament selection in shared memory
    for (int i = blockDim.x / 2; i > 0; i /= 2) {
        if (tid < i && tid + i < blockDim.x) {
            s_data[tid] = max(s_data[tid], s_data[tid + i]);
        }
        __syncthreads();
    }

    // Write result back to global memory
    if (tid == 0) {
        data[blockIdx.x] = s_data[0];
    }
}
