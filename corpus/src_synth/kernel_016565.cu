// task: Perform `int` state transition for a finite state machine, writing new state to global `int` array
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   state_in: input state values
// bounds: gridDim.x * blockDim.x >= number of states
// launch: 1D grid, 1D block, no shared memory
extern "C" __global__ void kernel_entry(int* state_out, const int* state_in) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        // Perform the state transition logic here
        // Example: state_out[idx] = some_transition_function(state_in[idx]);
        state_out[idx] = state_in[idx];  // Dummy transition for demonstration
        __syncthreads();  // Ensure all reads are done before writing
    }
}
