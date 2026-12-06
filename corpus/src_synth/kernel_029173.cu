// task: Compute depth difference between two point clouds (float3, NN search, absolute difference)
// injection_type: war_data_race

#include <cuda_runtime.h>
#include <math.h>

// args:   d_output: output buffer for depth differences
//        d_input1: input point cloud 1
//        d_input2: input point cloud 2
//        size:     number of points in each point cloud
// bounds: size > 0, valid pointers to float3 arrays
// launch: gridDim.x * blockDim.x >= size

__device__ float euclidean_distance(const float3& a, const float3& b) {
    return sqrtf(powf(a.x - b.x, 2) + powf(a.y - b.y, 2) + powf(a.z - b.z, 2));
}

extern "C" __global__ void kernel_entry(float* d_output, const float3* d_input1, const float3* d_input2, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float3 point1 = d_input1[idx];
    float3 point2 = d_input2[idx];

    float distance = euclidean_distance(point1, point2);
    float difference = fabsf(distance - point1.z);

    // Remove or misplace the synchronization barrier
    __syncthreads();

    d_output[idx] = difference;
}
