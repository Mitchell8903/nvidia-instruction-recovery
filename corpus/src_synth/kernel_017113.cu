// task: Test AABB-AABB collision (float3 min, float3 max)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   aMin - min of first AABB, aMax - max of first AABB, bMin - min of second AABB, bMax - max of second AABB
// bounds: None
// launch: Grid-stride loop with no assumptions on block or grid size

extern "C" __global__ void kernel_entry(float3* aMin, float3* aMax, float3* bMin, float3* bMax, char* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 1) { // Assuming only one pair to check
        float3 aMinValue = aMin[0];
        float3 aMaxValue = aMax[0];
        float3 bMinValue = bMin[0];
        float3 bMaxValue = bMax[0];

        char collision = (aMinValue.x <= bMaxValue.x && bMinValue.x <= aMaxValue.x &&
                         aMinValue.y <= bMaxValue.y && bMinValue.y <= aMaxValue.y &&
                         aMinValue.z <= bMaxValue.z && bMinValue.z <= aMaxValue.z);

        if (threadIdx.x == 0) { // Introduce barrier divergence
            __syncthreads();
        }

        result[0] = collision ? 1 : 0;
    }
}
