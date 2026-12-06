// task: Process `struct Packet {int src; int dest; int size;}` event, decrementing `int` link capacity and scheduling new event, using `atomicAdd` on global link array.
// injection_type: safe

#include <cuda_runtime.h>

struct Packet {
    int src;
    int dest;
    int size;
};

extern "C" __global__ void kernel_entry(Packet* events, int* links, int numEvents) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= numEvents) return;

    const Packet& event = events[tid];
    const int src = event.src;
    const int dest = event.dest;
    const int size = event.size;

    __syncthreads();

    if (src < 0 || src >= blockDim.x * gridDim.x || dest < 0 || dest >= blockDim.x * gridDim.x) return;

    atomicAdd(&links[src], -size);
    __syncthreads();
}
