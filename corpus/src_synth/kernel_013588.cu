// task: ADMM reconstruction, float, dual update step
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x [input], y [output], u [input], v [output]
// bounds: none
// launch: (gridSize, blockSize)
extern "C" __global__ void kernel_entry(float* x, float* y, float* u, float* v) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < 1024) { // Example size, adjust as needed
        v[idx] += x[idx] - u[idx]; // Removed atomicAdd and guard to introduce WAW race
    }
}
