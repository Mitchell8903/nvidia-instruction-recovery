// task: Implement a `global work-stealing deque` for `struct Task` objects using `atomic_cas` and `atomic_exch`.
// injection_type: raw_data_race

#include <cuda_runtime.h>

struct Task {
    int id;
    float value;
};

__device__ __inline__ int atomic_add(int* address, int increment) {
    return atomicAdd(address, increment);
}

extern "C" __global__ void kernel_entry(Task* queue, int* head, int* tail, int size, int count) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= count) return;

    int local_head = atomic_add(head, 1);
    if (local_head >= size) local_head -= size;

    // Race condition introduced by removing the __syncthreads()
    while (atomicCAS(&queue[local_head].id, -1, global_id) != -1);

    queue[local_head].value = global_id * 0.5f; // This read races with the write above
}
