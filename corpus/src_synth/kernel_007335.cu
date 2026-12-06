// task: Calculate lift force components on an object (float3)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float3* liftForce, const int numElements) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(numElements)) return;

    // Example calculation: lift force is proportional to the y-component of the input
    liftForce[idx].y = 0.1f * liftForce[idx].y; // oob_write here
    liftForce[idx].x = 0.0f;
    liftForce[idx].z = 0.0f;
}
