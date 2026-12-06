// task: Gather neighbor positions from global memory into shared memory (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos_ptr - pointer to global array of float positions
// bounds: pos_count must be a multiple of blockDim.x and less than or equal to 1024
// launch: gridDim.x * blockDim.x must be at least pos_count

__device__ __forceinline__ void gather_neighbors(float* pos_ptr, int pos_count, float* shared_pos) {
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < pos_count) {
        shared_pos[tid] = pos_ptr[gid];  // Remove the atomic write condition
    }
    __syncthreads();
}

extern "C" __global__ void kernel_entry(float* pos_ptr, float* shared_pos, int pos_count) {
    gather_neighbors(pos_ptr, pos_count, shared_pos);
}
