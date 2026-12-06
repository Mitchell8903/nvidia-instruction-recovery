// task: Grouped count distinct for int32 values within each group, using per-block hash sets.
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input int32 array, group_ids: corresponding group ids, n_elements: number of elements in data
// bounds: n_elements <= 1024 * blockDim.x * gridDim.x, 0 <= group_ids[i] < gridDim.y
// launch: (n_elements + blockDim.x - 1) / blockDim.x, gridDim.y

extern "C" __global__ void kernel_entry(int32_t* data, int32_t* group_ids, int32_t n_elements, int32_t* output) {
    extern __shared__ int32_t shared_memory[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gid = blockIdx.y;

    // Initialize shared memory
    if (tid < 1024) {
        shared_memory[tid] = 0;
    }
    __syncthreads();

    // Group id for the current block
    int group_id = gid;

    // Grid stride loop to handle all elements
    for (int i = bid * blockDim.x + tid; i < n_elements; i += blockDim.x) {
        if (group_ids[i] == group_id) {
            // Atomic add to shared memory
            atomicAdd(&shared_memory[tid], 1);
        }
    }

    __syncthreads();

    // Reduce within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid + s < 1024) {
            shared_memory[tid] += shared_memory[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (tid == 0) {
        output[group_id] = shared_memory[0];
    }
}
