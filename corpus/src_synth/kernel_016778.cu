// task: Filter `long` time-stamped events using `__ballot_sync` to identify events within a `shared memory` `long` time window.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   events: long* - input array of time-stamped events, timestamps are in nanoseconds
// bounds: events is at least 1024 elements long, stride is positive
// launch: gridDim.x * blockDim.x >= ceil(numEvents / stride)
extern "C" __global__ void kernel_entry(long* events, int stride) {
    const long numEvents = gridDim.x * blockDim.x;
    const long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numEvents) {
        const long eventTime = events[idx];
        const long windowStart = eventTime - 1000000000L; // 1 second
        const long windowEnd = eventTime + 1000000000L;   // 1 second

        __shared__ long sharedEvents[256];
        int tid = threadIdx.x;
        if (tid < blockDim.x) {
            sharedEvents[tid] = events[idx * stride + tid];
        }
        if (tid % 2 == 0) { __syncthreads(); } // Divergent barrier

        bool inWindow = false;
        for (int i = 0; i < blockDim.x; ++i) {
            long eventTime = sharedEvents[i];
            if (eventTime >= windowStart && eventTime <= windowEnd) {
                inWindow = true;
                break;
            }
        }

        __shared__ int mask[32];
        int laneId = tid & 31;
        int balloted = __ballot_sync(0xffffffff, inWindow);
        if (laneId == 0) {
            mask[tid / 32] = balloted;
        }
        __syncthreads();

        bool anyInWindow = false;
        for (int i = 0; i < blockDim.x / 32; ++i) {
            anyInWindow |= ((mask[i] >> laneId) & 1);
        }

        if (anyInWindow) {
            events[idx * stride + tid] = eventTime;
        } else {
            events[idx * stride + tid] = -1L; // Mark as out of window
        }
    }
}
