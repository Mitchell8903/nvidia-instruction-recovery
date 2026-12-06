// task: Compute point cloud average curvature (float, `grid_group` reduction)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   points - input point cloud data
// bounds: points is a float array of size at least gridDim.x * blockDim.x * 3
// launch: 1D or 2D grid with each thread processing a single point

extern "C" __global__ void kernel_entry(const float* points, float* curvature) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x * 3) return;

    float x = points[idx];
    float y = points[idx + 1]; // oob read here
    float z = points[idx + 2];

    // Compute curvature (simple approximation for demonstration)
    float k = (x*x + y*y + z*z) / (x*x + y*y);

    // Reduce to shared memory
    __shared__ float s_curvature[256];
    int tid = threadIdx.x;
    s_curvature[tid] = k;
    __syncthreads();

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) s_curvature[tid] += s_curvature[tid + s];
        __syncthreads();
    }

    // Write result to global memory from the first thread in each block
    if (tid == 0) {
        atomicAdd(curvature, s_curvature[0]);
    }
}
