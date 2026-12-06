// task: Perform track finding using a segment-linking algorithm (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_data: Pointer to float data on device
// bounds: gridDim.x * blockDim.x must be at least the number of elements in input_data
// launch: 1D grid, 1D block with dynamic shared memory size based on block size

extern "C" __global__ void kernel_entry(float* input_data, int* output_flags) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Example operation: find the maximum value in the array
    extern __shared__ float shared_mem[];
    int tid = threadIdx.x;
    shared_mem[tid] = input_data[idx];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_mem[tid] = max(shared_mem[tid], shared_mem[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        output_flags[idx] = shared_mem[0]; // OOB write: access out of bounds
    }
}
