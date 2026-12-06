// task: Compute inertia tensor for a rigid body (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   mass: float - mass of the rigid body
// bounds: none
// launch: grid-stride loop, no special bounds or launch contract needed

extern "C" __global__ void kernel_entry(float *inertia_tensor, float mass) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 3) {
        inertia_tensor[idx] = mass * (1.0f / 12.0f);
        inertia_tensor[3 + idx] = 0.0f;
        inertia_tensor[6 + idx] = 0.0f;
    }
}
