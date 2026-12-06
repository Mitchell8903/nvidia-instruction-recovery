// task: Spline interpolate polyline (float, generate denser points)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   pos: input polyline points [N][2], N: number of points
// bounds: N >= 2
// launch: threads per block = min(1024, ceil(N/2)), grid size = ceil(N/2)
extern "C" __global__ void kernel_entry(float* pos) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x / 2) {
        int i = 2 * idx;
        int j = i + 1;

        float t = threadIdx.x / static_cast<float>(blockDim.x - 1);
        pos[i * 2] = (1 - t) * pos[j * 2] + t * pos[(j + 1) * 2];
        pos[i * 2 + 1] = (1 - t) * pos[j * 2 + 1] + t * pos[(j + 1) * 2 + 1];

        // Removed __syncthreads()
    }
}
