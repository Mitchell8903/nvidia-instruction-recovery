// task: JFA propagation with irregular jump patterns (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   u_in[gridSize]: input array of floats
// bounds: gridSize > 0, u_in is accessible on device
// launch: N/A

__device__ float propagate_value(float value, int jump) {
    return value + static_cast<float>(jump);
}

extern "C" __global__ void kernel_entry(float* u_out, const float* u_in, int gridSize, int jumpPattern[], int jumpSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridSize) {
        return;
    }

    float value = u_in[idx];
    for (int i = 0; i < jumpSize; ++i) {
        int nextIdx = idx + jumpPattern[i];
        if (nextIdx >= 0 && nextIdx < gridSize) {
            value = propagate_value(value, jumpPattern[i]);
        }
    }

    u_out[idx] = value;
}
