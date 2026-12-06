// task: Build Bounding Volume Hierarchy (BVH) for 3D triangles (float, top-down build)
// injection_type: safe

// args:   triangles (pointer to array of floats), triangleCount (int), outputBVH (pointer to array of floats)
// bounds: none
// launch: grid stride loop, any positive grid/block size

#include <cuda_runtime.h>

__device__ float3 triangleCenter(const float* triangles, int index) {
    return make_float3(triangles[index * 9], triangles[index * 9 + 1], triangles[index * 9 + 2]);
}

__device__ float distanceSquared(float3 a, float3 b) {
    return (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z);
}

extern "C" __global__ void kernel_entry(const float* triangles, int triangleCount, float* outputBVH) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= triangleCount / 2) return;

    // Calculate bounding boxes for each pair of triangles
    int i1 = static_cast<int>(index * 2);
    int i2 = i1 + 1;
    float3 center1 = triangleCenter(triangles, i1);
    float3 center2 = triangleCenter(triangles, i2);

    // Find the bounding box for the pair
    float minx = fminf(fminf(center1.x, center2.x), fminf(center1.x + 1.0f, center2.x + 1.0f));
    float maxx = fmaxf(fmaxf(center1.x, center2.x), fmaxf(center1.x + 1.0f, center2.x + 1.0f));
    float miny = fminf(fminf(center1.y, center2.y), fminf(center1.y + 1.0f, center2.y + 1.0f));
    float maxy = fmaxf(fmaxf(center1.y, center2.y), fmaxf(center1.y + 1.0f, center2.y + 1.0f));
    float minz = fminf(fminf(center1.z, center2.z), fminf(center1.z + 1.0f, center2.z + 1.0f));
    float maxz = fmaxf(fmaxf(center1.z, center2.z), fmaxf(center1.z + 1.0f, center2.z + 1.0f));

    // Store the bounding box
    outputBVH[index * 6] = minx;
    outputBVH[index * 6 + 1] = miny;
    outputBVH[index * 6 + 2] = minz;
    outputBVH[index * 6 + 3] = maxx;
    outputBVH[index * 6 + 4] = maxy;
    outputBVH[index * 6 + 5] = maxz;

    __syncthreads();
}
