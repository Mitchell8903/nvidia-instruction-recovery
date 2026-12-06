// task: Simulate agent communication by broadcasting messages (int, local neighborhood)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   msg_ptr: pointer to message buffer
//         grid_dim: dimensions of the grid
// bounds: grid_dim is positive and at least 1 in all dimensions
// launch: grid stride loop, one thread per element
extern "C" __global__ void kernel_entry(int* msg_ptr, int grid_dim) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < grid_dim) {
        // Broadcast message to all threads in the same block
        for (int i = 0; i < blockDim.x; ++i) {
            msg_ptr[idx] = threadIdx.x;  // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS
        }
        __syncthreads();
    }
}
