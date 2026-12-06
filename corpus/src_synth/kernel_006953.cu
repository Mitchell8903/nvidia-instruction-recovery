// task: Calculate radius of gyration for a molecule (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   positions - pointer to molecule positions (float4), n - number of atoms (int)
// bounds: positions is a valid pointer, n > 0
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float4* positions, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(n)) { // Change to out-of-bounds read
        float4 pos = positions[idx];
        float x2 = pos.x * pos.x;
        float y2 = pos.y * pos.y;
        float z2 = pos.z * pos.z;
        __syncthreads();

        float radius = sqrt(x2 + y2 + z2);
        positions[idx].w = radius;
    }
}
