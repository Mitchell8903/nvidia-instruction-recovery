// task: Reinitialize `float` buffer occupancy for `int` network nodes if a reset event is detected (grid-wide cooperative group).
// injection_type: divergent_thread

// args:   char* buffer - output buffer, short nodes - number of network nodes, int reset_event - reset event flag
// bounds: nodes > 0, buffer size >= nodes * sizeof(float)
// launch: grid-stride loop with cooperative groups

extern "C" __global__ void kernel_entry(char* buffer, short nodes, int reset_event) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nodes && reset_event != 0) {
        ((float*)buffer)[idx] = 0.0f;
    }
    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
}
