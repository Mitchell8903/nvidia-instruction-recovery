// task: Implement `warp-level merge` of two `long` timestamped `event streams` from shared memory into global memory.
// injection_type: divergent_thread

// args:   event1: input event stream 1, event2: input event stream 2, output: merged output, size: number of events in each stream
// bounds: both input streams must be of equal length and size > 0
// launch: gridDim.x * blockDim.x >= size

extern "C" __global__ void kernel_entry(long* event1, long* event2, long* output, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int index = bid * blockDim.x + tid;

    if (index < size) {
        long e1 = event1[index];
        long e2 = event2[index];

        // Merge events by timestamp
        if (tid % 2 == 0) { // Divergent condition
            output[index] = e1;
        } else {
            output[index] = e2;
        }
    }

    __syncthreads(); // Barrier inside the divergent branch
}
