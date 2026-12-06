// task: Utilize warp-level voting (__ballot_sync) for active paths (int).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data_in - input int array; size - number of elements in the array
// bounds: size > 0
// launch: gridDim.x * blockDim.x >= size

__device__ int vote(int tid, int data) {
    unsigned mask = __ballot_sync(0xFFFFFFFF, data == tid);
    return __popc(mask);
}

extern "C" __global__ void kernel_entry(const int* data_in, int* result, const int size) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        int active_count = vote(tid, data_in[idx]);
        if (tid == 0) {
            result[blockIdx.x] = active_count;
        }
    }

    // Removed the syncthreads() to introduce WAR race
}
