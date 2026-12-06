// task: Generate bounding volumes (OBBs) for mesh clusters (float3 center, float3 axes)
// injection_type: divergent_thread

#include <cuda_runtime.h>

struct OBB {
    float3 center;
    float3 axes[3];
};

extern "C" __global__ void kernel_entry(OBB* obbs, const float3* centers, const float3* axes, int numObbs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numObbs) {
        OBB&obb = obbs[idx];
        obb.center = centers[idx];
        for (int i = 0; i < 3; ++i) {
            obb.axes[i] = axes[idx * 3 + i];
        }
        __syncthreads(); // Injected barrier
    }
}
