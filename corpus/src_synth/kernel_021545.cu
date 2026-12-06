// task: Update float slime mould positions for a high-dimensional problem
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* pos, const float* vel, int dim, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    for (int d = 0; d < dim; ++d) {
        long long offset = idx * dim + d;
        pos[offset] += vel[offset]; // Removed __syncthreads()
    }
}
