// task: Update agent internal clock with double precision (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   dt - time step to add to the clock
// bounds: dt is a non-negative value
// launch: grid-stride loop over the agents

extern "C" __global__ void kernel_entry(double* agent_clocks, double dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < agent_clocks[0]) {
        agent_clocks[idx] += dt;
    }
}
