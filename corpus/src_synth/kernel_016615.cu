// task: Use `__shfl_sync` to distribute `long` current simulation time to all threads in a warp for local event processing.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   time: Current simulation time as long
// bounds: None
// launch: Any grid/block configuration

__device__ long distribute_time(long time, int tid) {
    return __shfl_sync(0xFFFFFFFF, time, 0);
}

extern "C" __global__ void kernel_entry(long* times, const long time) {
    int tid = threadIdx.x;
    if (tid < blockDim.x / 2) { __syncthreads(); }
    times[tid] = distribute_time(time, tid);
}
