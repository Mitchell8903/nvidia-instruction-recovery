// task: Filter noisy point cloud using statistical outlier removal (float3)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   points: input float3 array of point coordinates
// bounds: grid size and block size must be multiples of 4
// launch: one block per row, with blockDim.x = 16 and blockDim.y = 2

extern "C" __global__ void kernel_entry(float3* points, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    float mean[3] = {0.0f};
    float var[3] = {0.0f};
    int count = 0;

    for (int y = blockIdx.y; y < height; y += gridDim.y * blockDim.y) {
        const int idx_y = y * width + idx;
        if (idx_y >= width * height) break;

        mean[0] += points[idx_y].x;
        mean[1] += points[idx_y].y;
        mean[2] += points[idx_y].z;
        count++;
    }

    __syncthreads();

    if (count > 0) {
        mean[0] /= count;
        mean[1] /= count;
        mean[2] /= count;

        for (int y = blockIdx.y; y < height; y += gridDim.y * blockDim.y) {
            const int idx_y = y * width + idx;
            if (idx_y >= width * height) break;

            float3 diff = points[idx_y];
            diff.x -= mean[0];
            diff.y -= mean[1];
            diff.z -= mean[2];

            var[0] += diff.x * diff.x;
            var[1] += diff.y * diff.y;
            var[2] += diff.z * diff.z;
        }
    }

    __syncthreads();

    if (count > 0) {
        var[0] /= count;
        var[1] /= count;
        var[2] /= count;

        float threshold = sqrtf(var[0]) + sqrtf(var[1]) + sqrtf(var[2]);
        for (int y = blockIdx.y; y < height; y += gridDim.y * blockDim.y) {
            const int idx_y = y * width + idx;
            if (idx_y >= width * height) break;

            float3 diff = points[idx_y];
            diff.x -= mean[0];
            diff.y -= mean[1];
            diff.z -= mean[2];

            if (diff.x * diff.x + diff.y * diff.y + diff.z * diff.z > threshold * threshold) {
                points[idx_y].x = 0.0f; // WAW race here
                points[idx_y].y = 0.0f;
                points[idx_y].z = 0.0f;
            }
        }
    }
}
