// task: Batched calculation of 2D object orientations from velocity vectors (float2)
// injection_type: safe

#include <cuda_runtime.h>

// args:   vel: float2 input velocities, out: float output angles in radians, numObjects: int number of objects
// bounds: numObjects > 0
// launch: grid-stride loop; sync after each thread's computation

__device__ float calculateOrientation(float2 vel) {
    return atan2f(vel.y, vel.x);
}

extern "C" __global__ void kernel_entry(float2* vel, float* out, int numObjects) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(numObjects)) {
        out[idx] = calculateOrientation(vel[idx]);
    }
}
