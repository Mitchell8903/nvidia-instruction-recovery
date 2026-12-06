// task: Perform `long` integer division to calculate `int` bucket index for event priority queue.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   events: pointer to array of long integers representing event priorities
//         numEvents: number of events in the array
// bounds: events is not NULL, 0 <= index < numEvents
// launch: grid stride loop over events

__device__ int calculateBucketIndex(long priority) {
    const int maxPriority = 100; // Example maximum priority
    return static_cast<int>(priority / (maxPriority / 10));
}

extern "C" __global__ void kernel_entry(long* events, int numEvents, int* buckets) {
    long long globalIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIndex >= numEvents) {
        return;
    }

    long priority = events[static_cast<int>(globalIndex)];
    int bucketIndex = calculateBucketIndex(priority);

    // Ensure bounds
    bucketIndex = max(0, min(bucketIndex, 9)); // Assuming 10 buckets

    __shared__ int sharedBuckets[10];
    if (threadIdx.x < 10) {
        sharedBuckets[threadIdx.x] = buckets[threadIdx.x];
    }
    __syncthreads();

    if (threadIdx.x == bucketIndex % 2) { // Introduce divergence
        atomicAdd(&sharedBuckets[bucketIndex], 1);
    }
    __syncthreads(); // Barrier inside the divergent branch

    if (threadIdx.x == 0) {
        for (int i = 0; i < 10; ++i) {
            buckets[i] += sharedBuckets[i];
        }
    }
}
