// task: Solve 2x2 linear system for flow (float, using pre-computed inverse)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   a0, a1, a2, a3: elements of the matrix (float)
// bounds: none
// launch: gridDim.x * blockDim.x = 4; gridDim.y * blockDim.y = 1
extern "C" __global__ void kernel_entry(const float* a, float* b) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < 4) {
        b[idx] = a[0] * b[idx] + a[1]; // Removed barrier here
        __syncthreads(); // Added barrier here
        b[idx] = a[2] * b[idx] + a[3];
    }
}
