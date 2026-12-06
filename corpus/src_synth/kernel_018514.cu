// task: Gather bounding box coordinates based on indices (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* coords - output array of bounding box coordinates
// bounds: coords is large enough to hold 6 * num_indices floats
// launch: num_indices > 0, gridDim.x * blockDim.x >= num_indices

extern "C" __global__ void kernel_entry(float* coords, int* indices, int num_indices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_indices) {
        int index = indices[idx];
        coords[6 * idx + 1] = index; // ymin
    }
}
