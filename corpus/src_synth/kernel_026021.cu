// task: Update all parameters for a single component in Gibbs sampling (float, in-place)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* params - pointer to the parameters array, char* comp_id - pointer to the component ID
// bounds: params is a valid pointer, comp_id is a single character representing the component ID
// launch: grid size (block count) should be equal to the number of components, block size should be 1 thread per component

extern "C" __global__ void kernel_entry(float* params, char* comp_id) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= blockDim.x * gridDim.x) return;

    // Assuming the component ID is a single character that corresponds to an index in the parameters array
    int param_idx = static_cast<int>(comp_id[tid]);

    // Bounds check for params access
    if (param_idx < 0 || param_idx >= blockDim.x * gridDim.x - 1) { // Changed from < blockDim.x * gridDim.x to < blockDim.x * gridDim.x - 1
        return;
    }

    // Example operation: update parameter with a simple increment
    __shared__ float shared_param;
    shared_param = params[param_idx];
    __syncthreads();

    // Perform some operation on the parameter (e.g., add 1)
    shared_param += 1.0f;

    // Write back to global memory
    params[param_idx] = shared_param;
}
