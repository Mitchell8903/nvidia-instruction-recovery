// task: Perform `double` precision value interpolation for continuous state changes between discrete events
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   double* states - input array of discrete event states
//        int* times    - input array of timestamps for each state
//        double target_time - the time at which to interpolate a state
// bounds: 0 <= i < N-1, where N is the number of events. states and times are valid for this range.
// launch: Launch with grid size equal to the number of discrete events minus one.

__device__ double linear_interpolate(double state0, double state1, double t0, double t1, double target_t) {
    return (target_t - t0) / (t1 - t0) * state1 + (t1 - target_t) / (t1 - t0) * state0;
}

extern "C" __global__ void kernel_entry(double* states, int* times, double target_time, double* output_state) {
    int index = blockIdx.x;
    if (index >= blockDim.x || index == 0) return; // Bounds check

    __shared__ double shared_states[2];
    __shared__ int shared_times[2];

    shared_states[0] = states[index - 1];
    shared_states[1] = states[index];
    shared_times[0] = times[index - 1];
    shared_times[1] = times[index];

    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }

    if (target_time <= static_cast<double>(shared_times[0])) {
        *output_state = shared_states[0];
    } else if (target_time >= static_cast<double>(shared_times[1])) {
        *output_state = shared_states[1];
    } else {
        *output_state = linear_interpolate(shared_states[0], shared_states[1], shared_times[0], shared_times[1], target_time);
    }
}
