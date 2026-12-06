// task: Calculate length of a float3 vector (float3 vector, float length)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   v - input float3 vector; l - output float length
// bounds: v and l must be valid pointers in global memory
// launch: grid-stride loop required

extern "C" __global__ void kernel_entry(float3 *v, float *l) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Introduce out-of-bounds read by removing the bounds check
    float3 vec = v[idx];  // Potential out-of-bounds access here
    float lengthSquared = vec.x * vec.x + vec.y * vec.y + vec.z * vec.z;
    l[idx] = sqrtf(lengthSquared);
}
