// task: Batched point doubling (2P) on Edwards curve, complete formulas.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points - input points in Edwards curve form (x, y)
// bounds: points must be aligned to 32 bytes for shared memory access
// launch: grid size should be a multiple of the block size

extern "C" __global__ void kernel_entry(float* points, int num_points) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int pid = bid * blockDim.x + tid;

    if (pid >= num_points) return;

    // Load points into shared memory
    extern __shared__ float s_points[];
    s_points[tid] = points[pid];
    __syncthreads();

    // Access shared memory
    float x1 = s_points[tid];
    float y1 = s_points[tid + blockDim.x];

    // Edwards curve point doubling formulas
    float A = 1.0f - (x1 * x1) * (y1 * y1);
    float X3 = 2.0f * x1 * y1 * A;
    float Y3 = (1.0f + x1 * x1) * ((1.0f - x1 * x1) * A - y1 * y1);

    // Store results back to global memory
    points[pid] = X3;  // WAW race here: multiple threads write to the same address
    points[pid + num_points] = Y3;

    __syncthreads();
}
