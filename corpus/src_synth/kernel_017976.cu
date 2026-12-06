// task: Generate a 3D cost map from multiple sensor inputs (float, weighted average).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* costMap - output 3D cost map, float* sensorData1 - first sensor data, float* sensorData2 - second sensor data, int width - grid width, int height - grid height, int depth - grid depth, float weight1 - weight for first sensor data, float weight2 - weight for second sensor data
// bounds: width > 0, height > 0, depth > 0, costMap is at least width * height * depth floats, sensorData1 is at least width * height * depth floats, sensorData2 is at least width * height * depth floats
// launch: blockIdx.x corresponds to x coordinate in the grid, blockIdx.y corresponds to y coordinate, blockIdx.z corresponds to z coordinate

__device__ float computeWeightedAverage(float data1, float data2, float weight1, float weight2) {
    return (data1 * weight1 + data2 * weight2) / (weight1 + weight2);
}

extern "C" __global__ void kernel_entry(float* costMap, const float* sensorData1, const float* sensorData2, int width, int height, int depth, float weight1, float weight2) {
    long long index = blockIdx.z * width * height + blockIdx.y * width + blockIdx.x;

    if (index >= static_cast<long long>(width * height * depth)) return;

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    costMap[index] = computeWeightedAverage(sensorData1[index], sensorData2[index], weight1, weight2);
}
