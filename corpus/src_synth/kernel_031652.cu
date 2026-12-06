// task: EMT component model state update (inductor current, capacitor voltage, double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   i_in : input current to inductor (float)
// bounds: None
// launch: None

__device__ void update_emt_state(float* inductor_current, float* capacitor_voltage, float i_in) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    __shared__ float shared_inductor_current[256];
    __shared__ float shared_capacitor_voltage[256];

    shared_inductor_current[threadIdx.x] = inductor_current[idx];
    shared_capacitor_voltage[threadIdx.x] = capacitor_voltage[idx];
    __syncthreads();

    // Update inductor current
    if (threadIdx.x < 128) {
        shared_inductor_current[threadIdx.x] += i_in;
    }

    // Update capacitor voltage (simplified model, no time step)
    shared_capacitor_voltage[threadIdx.x] = shared_inductor_current[threadIdx.x];

    __syncthreads();
    
    inductor_current[idx] = shared_inductor_current[threadIdx.x];
    capacitor_voltage[idx] = shared_capacitor_voltage[threadIdx.x];
}

extern "C" __global__ void kernel_entry(float* inductor_current, float* capacitor_voltage, float i_in) {
    update_emt_state(inductor_current, capacitor_voltage, i_in);
}
