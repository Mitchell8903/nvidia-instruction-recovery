// task: Use `cooperative_groups::thread_block` to implement a `shared memory lock-free queue` for `int` task IDs.
// injection_type: war_data_race

#include <cuda_runtime.h>
#include <cooperative_groups.h>

// args:   q: shared memory queue, task_id: int, enqueue: bool
// bounds: q must be a valid pointer to shared memory of size blockDim.x * 2
// launch: grid-stride loop with one block

__device__ __forceinline__ void lockFreeEnqueue(int* q, int task_id) {
    int head = atomicAdd(q + blockDim.x, 1);
    // Removed the __syncthreads() here to introduce a WAR race
    if (head < 2 * blockDim.x) {
        q[head] = task_id;
    }
}

extern "C" __global__ void kernel_entry(int* queue, int task_id, bool enqueue) {
    if (!enqueue) return;

    lockFreeEnqueue(queue, task_id);
}
