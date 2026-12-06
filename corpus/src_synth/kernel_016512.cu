// task: Sort block-local event `struct` array by `long` timestamp using shared memory sort
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   events - array of event structs to sort, count - number of elements in the array
// bounds: count > 0, events points to valid memory
// launch: block size must be power of two and less than or equal to 512

struct Event {
    long timestamp;
    char data[32];
};

__device__ void swap(Event& a, Event& b) {
    Event temp = a;
    a = b;
    b = temp;
}

extern "C" __global__ void kernel_entry(Event* events, int count) {
    extern __shared__ Event sharedMem[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = bid * blockDim.x + tid;
    const int sindex = tid;

    if (gid < count) {
        sharedMem[sindex] = events[gid];
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && tid % 2 == 0) {  // Introduce barrier divergence
            if (sharedMem[sindex].timestamp > sharedMem[sindex + s].timestamp) {
                swap(sharedMem[sindex], sharedMem[sindex + s]);
            }
        }
        __syncthreads();
    }

    if (gid < count) {
        events[gid] = sharedMem[sindex];
    }
}
