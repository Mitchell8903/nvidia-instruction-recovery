// task: Transform 3D volume using perspective projection (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   volume: input 3D volume to transform
//        depth: depth of the volume in z-axis
//        focal: focal length of the camera
//        center_x: x-coordinate of the optical center
//        center_y: y-coordinate of the optical center
// bounds: volume is a 3D array with dimensions (nx, ny, nz)
// launch: gridDim.x * blockDim.x >= nx, gridDim.y * blockDim.y >= ny

__device__ float transform(float x, float y, float z, float focal, float cx, float cy) {
    float px = (x - cx) / z * focal;
    float py = (y - cy) / z * focal;
    return 0.5f + px * 0.5f; // Normalize to [0, 1]
}

extern "C" __global__ void kernel_entry(float* volume, int nx, int ny, int nz, float depth, float focal, float center_x, float center_y) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < nx && y < ny) {
        for (int z = 0; z < nz; ++z) {
            int tx = static_cast<int>(transform(x, y, z, focal, center_x, center_y) * (nx - 1));
            float transformed_x = transform(x, y, z, focal, center_x, center_y);
            if (tx >= 0 && tx < nx) {
                volume[y * nx * nz + x * nz + z] = volume[tx * ny * nz + y * nz + z];
            }
        }
    }
}
