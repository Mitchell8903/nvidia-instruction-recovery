// task: Point cloud classification by height threshold (float, output labels)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points: input point cloud data as float4 (x, y, z, unused)
// bounds: points is at least 1 element and launch config matches grid-stride loop
// launch: one thread per point

extern "C" __global__ void kernel_entry(float4* points, char* labels) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= gridDim.x * blockDim.x) return;

    float z = points[index].z; // read phase
    __syncthreads(); // missing barrier here
    if (z > 1.0f) {
        labels[index] = 1; // write phase
    } else {
        labels[index] = 0; // write phase
    }
}
