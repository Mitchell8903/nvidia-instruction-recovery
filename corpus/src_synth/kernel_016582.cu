// task: Update global `float` simulation clock by `double` min_event_time (atomic_add with reduction)
// injection_type: oob_read

// args:   g_clock: pointer to global float simulation clock; min_event_time: double minimum event time to add
// bounds: none, assumes valid pointers and initialized global clock
// launch: kernel is intended for use in a grid-stride loop with at least one block

extern "C" __global__ void kernel_entry(float* g_clock, double min_event_time) {
    __shared__ float s_min_event_time;
    
    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (tid == 0) {
        s_min_event_time = static_cast<float>(min_event_time);
    }
    __syncthreads();
    
    atomicAdd(g_clock, s_min_event_time); // OOB read here: g_clock is accessed with tid, but tid can be out of bounds
}
