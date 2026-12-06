// task: Compute cell centroids for unstructured polyhedral cells (float3)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float4 centroid(float4 p1, float4 p2) {
    return make_float4((p1.x + p2.x) * 0.5f, (p1.y + p2.y) * 0.5f, (p1.z + p2.z) * 0.5f, 0.0f);
}

extern "C" __global__ void kernel_entry(float4* points, float4* centroids, int* indices, int numPoints) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numPoints / 2) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        centroids[idx] = centroid(points[indices[idx * 2]], points[indices[idx * 2 + 1]]);
    }
}
