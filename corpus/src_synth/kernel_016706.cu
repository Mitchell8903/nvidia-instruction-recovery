// task: Filter `struct Event` objects based on `int` event type using a `global bloom filter` (atomic bitwise ops).
// injection_type: waw_data_race

#include <cuda_runtime.h>

struct Event {
    int type;
    char data[16];
};

__device__ void updateBloomFilter(int eventType, unsigned long long* bloomFilter) {
    __shared__ unsigned long long sharedBloom[32]; // Shared memory for bloom filter bits
    int idx = threadIdx.x % 64; // Assuming block size is a power of two <= 128
    if (idx < 32) {
        sharedBloom[idx] = bloomFilter[eventType];
    }
    __syncthreads();

    // Plain non-atomic write to introduce WAW race
    bloomFilter[eventType] = sharedBloom[idx];
}

extern "C" __global__ void kernel_entry(Event* events, int nEvents, int eventType, unsigned long long* bloomFilter) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx >= nEvents) return;

    Event event = events[globalIdx];
    if (event.type == eventType) {
        updateBloomFilter(eventType, bloomFilter);
    }
}
