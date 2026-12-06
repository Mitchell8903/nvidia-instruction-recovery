// task: Compute a histogram of 2D Voronoi cell areas (float, atomic add to histogram).
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, int num_points, int* hist, int K) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    float x = positions[2 * idx];
    float y = positions[2 * idx + 1];

    for (int i = 0; i <= num_points; ++i) { // Injected out-of-bounds read here
        if (i == idx) continue;

        float dx = x - positions[2 * i];
        float dy = y - positions[2 * i];
        float distance_squared = dx * dx + dy * dy;
        if (distance_squared > 0.0f) {
            int bin = static_cast<int>(K * sqrt(distance_squared));
            if (bin >= 0 && bin < K) {
                atomicAdd(&hist[bin], 1);
            }
        }
    }

    __syncthreads();
}
