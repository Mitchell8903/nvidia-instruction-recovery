// task: Determine the maximum bond length in a simulation (float, reduction)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* bonds, int num_bonds, float* max_length) {
    extern __shared__ float s_max[];

    int tid = threadIdx.x;
    s_max[tid] = -1.0f; // Initialize shared memory with a small value

    // Load global data into shared memory
    if (tid < num_bonds) {
        s_max[tid] = bonds[tid];
    }
    __syncthreads(); // Ensure all threads have loaded data

    // Reduce within the block using a grid-stride loop
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride && tid + stride <= num_bonds) { // Change the bound check to allow one past the end
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + stride]);
        }
        __syncthreads(); // Synchronize after each reduction step
    }

    // Write the result to global memory from block 0 thread
    if (tid == 0) {
        max_length[blockIdx.x * blockDim.x] = s_max[0];
    }
}
