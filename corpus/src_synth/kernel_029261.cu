// task: Transform point cloud and generate a normal map (float3, float3 normals, output to texture)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   points - input point cloud, normals - output normal map
// bounds: points is a 3D array of float3s with dimensions width x height x depth
// launch: gridDim.x * blockDim.x == width, gridDim.y * blockDim.y == height, gridDim.z * blockDim.z == depth

__device__ float3 normalize(float3 v) {
    float len = v.x * v.x + v.y * v.y + v.z * v.z;
    if (len > 0.0f) {
        len = 1.0f / sqrt(len);
    }
    return make_float3(v.x * len, v.y * len, v.z * len);
}

extern "C" __global__ void kernel_entry(float3* points, float3* normals, int width, int height, int depth) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width) {
        long long idy = blockIdx.y * blockDim.y + threadIdx.y;
        long long idz = blockIdx.z * blockDim.z + threadIdx.z;
        if (idy < height && idz < depth) {
            long long offset = idx + idy * width + idz * width * height;

            // Calculate normal using neighboring points
            float3 n0 = normalize(make_float3(
                points[offset - width * height].x - points[offset].x,
                points[offset - width * height].y - points[offset].y,
                points[offset - width * height].z - points[offset].z));
            float3 n1 = normalize(make_float3(
                points[offset + width * height].x - points[offset].x,
                points[offset + width * height].y - points[offset].y,
                points[offset + width * height].z - points[offset].z));
            float3 n2 = normalize(make_float3(
                points[offset - 1].x - points[offset].x,
                points[offset - 1].y - points[offset].y,
                points[offset - 1].z - points[offset].z));
            float3 n3 = normalize(make_float3(
                points[offset + 1].x - points[offset].x,
                points[offset + 1].y - points[offset].y,
                points[offset + 1].z - points[offset].z));

            if (threadIdx.x % 2 == 0) {
                __syncthreads();
            }

            normals[offset] = make_float3(
                (n0.x + n1.x) * 0.5f + (n2.x + n3.x) * 0.5f,
                (n0.y + n1.y) * 0.5f + (n2.y + n3.y) * 0.5f,
                (n0.z + n1.z) * 0.5f + (n2.z + n3.z) * 0.5f);
        }
    }
}
