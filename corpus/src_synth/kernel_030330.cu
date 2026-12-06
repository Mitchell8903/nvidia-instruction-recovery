// task: FEM compute curl-conforming basis functions (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* out - output array to store the computed values
// bounds: gridDim.x * blockDim.x = number of points, each point is a 3D vector
// launch: kernel should be launched with a 1D block size and sufficient blocks to cover all points

extern "C" __global__ void kernel_entry(float* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= gridDim.x * blockDim.x) {
        return;
    }

    // Example computation: store the index value in the output array
    out[idx] = static_cast<float>(idx);
}
