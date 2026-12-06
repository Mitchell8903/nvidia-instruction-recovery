// task: Tag cells for refinement based on flow gradients (int, AMR)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input float data array, flow_grads: input float flow gradient array, tags: output char tag array
// bounds: data and flow_grads must be at least size (gridDim.x * blockDim.x)
// launch: 1D grid of blocks, each block processes one element

extern "C" __global__ void kernel_entry(float* data, float* flow_grads, char* tags) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < blockDim.x * gridDim.x) {
        // Simple threshold-based refinement criteria
        if (flow_grads[idx] > 0.5f || flow_grads[idx] < -0.5f) {
            tags[idx] = 1; // Tag for refinement
        } else {
            tags[idx] = 0; // No refinement
        }
    }
}
