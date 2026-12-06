// task: Reschedule `struct Packet` based on `int` network congestion event, updating `long` arrival time in `global memory`.
// injection_type: safe

#include <cuda_runtime.h>

// args:   packets (pointer to struct Packet), congestion_event (int), num_packets (int)
// bounds: packets is a valid pointer to at least num_packets elements, congestion_event >= 0, num_packets > 0
// launch: grid-stride loop over packets

struct Packet {
    long arrival_time;
};

extern "C" __global__ void kernel_entry(Packet* packets, int congestion_event, int num_packets) {
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= num_packets) {
        return;
    }

    // Apply congestion event to packet arrival time
    packets[thread_id].arrival_time += congestion_event;

    __syncthreads();
}
