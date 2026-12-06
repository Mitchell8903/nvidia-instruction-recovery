// task: Insert `struct {int type; long time;}` event into a global lock-free skiplist
// injection_type: safe

#include <cuda_runtime.h>

struct Event {
    int type;
    long time;
};

extern "C" __global__ void kernel_entry(Event* skiplist, int listSize, int eventType, long eventTime) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= listSize) return;

    __shared__ Event sharedList[256];
    for (int i = 0; i < 256; ++i) {
        sharedList[i].type = -1;
        sharedList[i].time = -1;
    }
    __syncthreads();

    int insertIndex = tid;

    while (sharedList[insertIndex].time != -1) {
        __syncthreads();
        insertIndex = (insertIndex + 1) % 256;
    }

    sharedList[insertIndex] = {eventType, eventTime};
}
