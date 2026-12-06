// task: Perform `int` hash function for `struct Event` to map to `global memory` processing units.
// injection_type: war_data_race

#include <cuda_runtime.h>

struct Event {
    int id;
    float timestamp;
};

__device__ inline unsigned hash(int key) {
    key += ~(key << 15);
    key ^= (key >> 10);
    key += (key << 3);
    key ^= (key >> 6);
    key += ~(key << 11);
    key ^= (key >> 16);
    return static_cast<unsigned>(key);
}

extern "C" __global__ void kernel_entry(Event* events, int nEvents) {
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nEvents) return;

    Event event = events[tid];
    unsigned index = hash(event.id) % gridDim.x;

    // Memory safety: Ensure index is within bounds
    __syncthreads();
    extern __shared__ int shared_data[];
    if (threadIdx.x < blockDim.x && index < gridDim.x) {
        shared_data[threadIdx.x] = event.id;
        
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                shared_data[threadIdx.x] += shared_data[threadIdx.x + stride];
            }
        }

        __syncthreads(); // Missing barrier
        int result = shared_data[0];
        if (threadIdx.x == 0) {
            atomicAdd(&events[tid].id, result);
        }
    }
}
