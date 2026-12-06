// task: Calculate N quaternion derivatives for orientation control (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   quaternions: input quaternions (float4), derivatives: output quaternion derivatives (float4)
// bounds: quaternions is a pointer to an array of N elements, derivatives is a pointer to an array of N elements
// launch: 1D grid with block size that fits N
extern "C" __global__ void kernel_entry(float4* quaternions, float4* derivatives) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds check
    // if (idx >= N) return;

    // Example operation: compute the derivative of each quaternion component
    derivatives[idx].x = -quaternions[idx].x;
    derivatives[idx].y = -quaternions[idx].y;
    derivatives[idx].z = -quaternions[idx].z;
    derivatives[idx].w = quaternions[idx].w;

    __syncthreads();
}
