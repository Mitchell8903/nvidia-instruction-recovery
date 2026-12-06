// task: Generate vertex map (float disparity to float X,Y,Z)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_disparity: input disparity map, float*
// bounds: grid size matches disparity map dimensions, block size (x,y,z) = 16,16,1
// launch: <<<gridDim.x, blockDim.x>>>(d_disparity)
extern "C" __global__ void kernel_entry(float* d_disparity) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float disparity = d_disparity[idx];
    if (disparity == 0.0f) return; // Avoid division by zero

    float focal_length = 525.0f; // Example focal length
    float baseline = 1.0f; // Example baseline

    float X = (idx % gridDim.x - gridDim.x / 2) * focal_length / disparity;
    float Y = 0.0f; // Assuming no vertical shift
    float Z = baseline * focal_length / disparity;

    d_disparity[idx] = X; // Race here: read before write
    __syncthreads();
    d_disparity[gridDim.x * gridDim.y + idx] = Y;
    d_disparity[2 * gridDim.x * gridDim.y + idx] = Z;
}
