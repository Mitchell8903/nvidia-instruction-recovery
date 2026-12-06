// task: Apply a robust smoothing operator to remove outliers from float3 vertices
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input vertex data (float3), out: output vertex data (float3), threshold: outlier removal threshold (float)
// bounds: none, assumes in and out arrays are large enough for the given grid/block size
// launch: in/out arrays must be 4-byte aligned; gridDim.x * blockDim.x must be at least the number of vertices

extern "C" __global__ void kernel_entry(float3* in, float3* out, float threshold) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 3 * gridDim.x * blockDim.x / 4) return; // Early exit for redundant work

    float3 vertex = in[idx];
    float sumX = vertex.x, sumY = vertex.y, sumZ = vertex.z;
    int count = 1;

    // Grid-stride loop to collect neighbor data
    for (int i = 0; i < gridDim.x * blockDim.x / 4; ++i) {
        int neighborIdx = idx + (i * 4 + threadIdx.x) % 3 * gridDim.x * blockDim.x;
        if (neighborIdx >= 3 * gridDim.x * blockDim.x) break;

        float3 neighbor = in[neighborIdx];
        if (fabs(neighbor.x - vertex.x) < threshold && fabs(neighbor.y - vertex.y) < threshold && fabs(neighbor.z - vertex.z) < threshold) {
            sumX += neighbor.x;
            sumY += neighbor.y;
            sumZ += neighbor.z;
            ++count;
        }
    }

    __syncthreads();

    if (idx < 3 * gridDim.x * blockDim.x / 4) {
        out[idx].x = sumX; // WAW race: multiple threads may write to the same address
        out[idx].y = sumY;
        out[idx].z = sumZ;
    }
}
