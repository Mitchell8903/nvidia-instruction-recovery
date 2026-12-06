// task: Perform a cooperative group reduction to find minimum `long` timestamp across block events
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_events_ptr - pointer to the array of events, each event is a struct containing a timestamp
// bounds: input_events_ptr points to a valid array with at least 1 element and num_events > 0
// launch: launch with gridDim.x >= 1 and blockDim.x >= 1

extern "C" __global__ void kernel_entry(long long* input_events_ptr, int num_events) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    // Initialize shared memory
    extern __shared__ long long sdata[];
    if (idx < num_events) {
        sdata[threadIdx.x] = input_events_ptr[idx];
    } else {
        sdata[threadIdx.x] = LLONG_MAX;
    }
    // Removed __syncthreads() here

    // Cooperative group reduction to find the minimum timestamp
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] = min(sdata[threadIdx.x], sdata[threadIdx.x + s]);
        }
        __syncthreads();
    }

    // Write the result to global memory
    if (threadIdx.x == 0) {
        input_events_ptr[blockIdx.x] = sdata[0];
    }
}
