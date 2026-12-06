// task: Compute the optical depth for volume rendering (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   density_data: pointer to input volume data of type float, dims[3]: dimensions of the volume as int[3], output: pointer to output array of type float for optical depth, max_depth: maximum depth to consider as float
// bounds: dims[i] > 0 for i in [0,2]; density_data and output are allocated with sufficient size
// launch: gridDim.x * blockDim.x >= dims[0], gridDim.y * blockDim.y >= dims[1], gridDim.z * blockDim.z >= dims[2]

extern "C" __global__ void kernel_entry(float* density_data, int* dims, float* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= dims[0] || j >= dims[1] || k >= dims[2]) {
        return;
    }

    float depth = 0.0f;
    for (int ii = i; ii < dims[0]; ++ii) {
        depth += density_data[ii + j * dims[0] + k * dims[0] * dims[1]];
    }
    // Removed __syncthreads()
    output[i + j * dims[0] + k * dims[0] * dims[1]] = depth;
}
