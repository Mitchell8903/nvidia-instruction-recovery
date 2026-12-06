// task: Schedule `int` agent communication event between `int` agents, storing `int2` agent IDs and `long` time.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int N, int2* events, long* event_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;

    // Simulate communication event
    int src_id = idx;
    int dst_id = (idx + 1) % N;
    long time = static_cast<long>(clock64());

    events[idx] = make_int2(src_id, dst_id);
    *event_count = 1;  // WAW race: multiple threads will write to this address
}
