// task: Parallel partition primitives for BVH build using warp-level primitives (__shfl_sync, int pivot_idx).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_data (input data array), pivot_idx (pivot index for partitioning)
// bounds: gridDim.x * blockDim.x must be a power of two, blockDim.x is a power of two
// launch: 1D launch with grid size equal to the number of elements in input data divided by block size

extern "C" __global__ void kernel_entry(int* in_data, int pivot_idx) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int num_elements = blockDim.x * gridDim.x;

    __shared__ int shared_data[256];

    // Load data into shared memory
    if (tid < num_elements) {
        shared_data[tid] = in_data[tid];
    }

    // Warp shuffle-based partitioning
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        int partner = tid ^ (stride * 2);
        if (partner < num_elements && (tid % (stride * 4)) >= (stride * 2)) {
            shared_data[tid] = __shfl_up_sync(0xFFFFFFFF, shared_data[partner], stride, blockDim.x);
        }
    }

    // Write partitioned data back to global memory
    if (tid < num_elements) {
        in_data[tid] = shared_data[tid];
    }
}
