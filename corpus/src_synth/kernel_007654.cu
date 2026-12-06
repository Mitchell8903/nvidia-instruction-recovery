// task: Update density using a mixed-precision approach (float for positions, double for sum)
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos: positions in float
//         weights: weights in float
//         sum: double pointer to store the sum of weights
// bounds: None (positive grid/block sizes)
// launch: 1D grid-stride loop

__device__ __forceinline__
void update_density(float x, float y, float z, float weight, double* sum) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    atomicAdd(&sum[0], (double)weight);
}

extern "C" __global__ void kernel_entry(const float* pos, const float* weights, double* sum) {
    update_density(pos[3 * threadIdx.x + 0], pos[3 * threadIdx.x + 1], pos[3 * threadIdx.x + 2], weights[threadIdx.x], sum);
}
