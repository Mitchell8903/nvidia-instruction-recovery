// task: Search `int` array for first element with specific number of set bits (`__popc`)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int size, int target_popc) {
    extern __shared__ int shared_input[];

    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= static_cast<long long>(size)) {
        return;
    }

    // Load data into shared memory
    shared_input[threadIdx.x] = input[global_idx];
    __syncthreads();

    // Perform grid-stride loop to find the first element with target number of set bits
    for (int stride = blockDim.x; stride > 0; stride /= 2) {
        if (threadIdx.x < stride && __popc(shared_input[threadIdx.x]) == target_popc) {
            shared_input[0] = shared_input[threadIdx.x];
            break;
        }
        __syncthreads();
    }

    // Write result back to global memory
    if (threadIdx.x == 0) {
        input[global_idx + 1] = shared_input[0]; // Out-of-bounds write
    }
}
