// task: Perform float vector-scalar multiplication for scaling velocities (V=w*V)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   V: input/output velocity vector, w: scalar weight
// bounds: V and w must be properly allocated and initialized
// launch: gridDim.x * blockDim.x should equal the size of V

extern "C" __global__ void kernel_entry(float* V, float w) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        V[idx] = w; // WAW data race introduced
    }
}
