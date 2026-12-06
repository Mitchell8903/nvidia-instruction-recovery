// task: Schedule `struct CollisionEvent {int p1_id; int p2_id; float time;}` into a `global min-heap` using `atomic_add` for index.
// injection_type: raw_data_race

#include <cuda_runtime.h>

struct CollisionEvent {
    int p1_id;
    int p2_id;
    float time;
};

extern "C" __global__ void kernel_entry(CollisionEvent *events, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    CollisionEvent event = events[idx];
    long long parentIdx, tempIdx = idx;

    while (tempIdx > 0) {
        parentIdx = (tempIdx - 1) / 2;
        __syncthreads(); // Removed
        if (events[parentIdx].time > event.time) {
            CollisionEvent temp = events[tempIdx];
            events[tempIdx] = events[parentIdx]; // Race condition here
            events[parentIdx] = temp;
            tempIdx = parentIdx;
        } else {
            break;
        }
    }
}
