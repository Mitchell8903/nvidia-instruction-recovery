// task: Calculate distance `D` between whale and leader (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   posW: whale position (float3), posL: leader position (float3)
// bounds: none
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float *posW, float *posL, float *dist) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= 1) { // Assuming one whale and one leader
        float3 wPos = *(float3 *)(&posW[0]);
        float3 lPos = *(float3 *)(&posL[0]);
        dist[idx] = sqrtf((wPos.x - lPos.x) * (wPos.x - lPos.x) +
                          (wPos.y - lPos.y) * (wPos.y - lPos.y) +
                          (wPos.z - lPos.z) * (wPos.z - lPos.z));
    }
}
