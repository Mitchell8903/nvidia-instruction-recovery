// task: Clamp float3 vertex positions to a given AABB
// injection_type: safe

#include <cuda_runtime.h>

// args:   float3* vertices - pointer to array of vertex positions, int n - number of vertices, float3 minBox - minimum corner of AABB, float3 maxBox - maximum corner of AABB
// bounds: n > 0, minBox <= maxBox element-wise
// launch: grid-stride loop over vertices

__device__ void clampToAABB(float3 &v, float3 minBox, float3 maxBox) {
    v.x = fmaxf(fminf(v.x, maxBox.x), minBox.x);
    v.y = fmaxf(fminf(v.y, maxBox.y), minBox.y);
    v.z = fmaxf(fminf(v.z, maxBox.z), minBox.z);
}

extern "C" __global__ void kernel_entry(float3* vertices, int n, float3 minBox, float3 maxBox) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        clampToAABB(vertices[idx], minBox, maxBox);
    }
}
