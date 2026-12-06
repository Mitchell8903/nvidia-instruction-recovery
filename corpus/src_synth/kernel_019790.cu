// task: Perform outlier rejection for 3D points using local neighborhood density (float, K-NN search).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* points,  // args: input 3D points (N, 3)
    float* densities,   // args: output densities for each point (N)
    int N,              // bounds: number of points
    int K               // bounds: size of the local neighborhood
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float density = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int neighbor_idx = idx + (threadIdx.y * blockDim.x + k);
        // Out-of-bounds write vulnerability: off-by-one error
        densities[neighbor_idx] = 1.0f; // Writing to out-of-bounds index
    }
    densities[idx] = density;
}
