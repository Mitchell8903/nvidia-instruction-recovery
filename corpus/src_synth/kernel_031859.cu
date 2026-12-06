// task: Update traffic signal states based on a fixed-time plan (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   int current_time - current time in seconds
// bounds: 0 <= current_time < INT_MAX
// launch: grid stride loop over all signal states

extern "C" __global__ void kernel_entry(int* signal_states, int num_signals, int fixed_plan_period, int current_time) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(num_signals)) return;

    // Calculate the offset within the fixed time plan
    int offset = current_time % fixed_plan_period;

    // Update the signal state based on the offset
    if (offset < 10) {
        signal_states[index] = 0; // Red
    } else if (offset < 20) {
        signal_states[index] = 1; // Yellow
    } else if (offset < 30) {
        signal_states[index] = 2; // Green
    } else {
        signal_states[index] = 0; // Red
    }

    __syncthreads();
}
