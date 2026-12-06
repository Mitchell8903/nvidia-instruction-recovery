// task: Apply constriction factor to PSO velocity update (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   vel:        [out] Velocity array
//         constr_fact:[in] Constriction factor
// bounds: vel is a 1D array of floats; constr_fact is a single float
// launch: 1 block, N threads where N is the size of the velocity array

extern "C" __global__ void kernel_entry(float* vel, float constr_fact) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        vel[idx] *= constr_fact;
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
    }
}
