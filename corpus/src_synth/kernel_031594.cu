// task: Time-domain data logging (store state variables, double array per time step)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data: pointer to double array for time-domain data, state: pointer to char array for state variables, ts_steps: number of time steps, state_size: size of the state variables array
// bounds: data and state arrays are allocated with sufficient space, ts_steps > 0, state_size > 0
// launch: grid-stride loop over time steps, block size should be at least ts_steps

extern "C" __global__ void kernel_entry(double* data, char* state, int ts_steps, int state_size) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < ts_steps) {
        // Initialize state variables if needed
        for (int i = 0; i < state_size; ++i) {
            state[tid * state_size + i] = 0; // Example initialization, adjust as needed
        }
        
        // Move syncthreads here to introduce RAW race
        __syncthreads();
        
        // Store state variables in the double array
        for (int i = 0; i < state_size; ++i) {
            data[tid * state_size + i] = static_cast<double>(state[tid * state_size + i]); // Example conversion, adjust as needed
        }
    }
}
