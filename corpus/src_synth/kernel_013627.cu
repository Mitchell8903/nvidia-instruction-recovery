// task: MLEM update, float, with resolution modeling incorporated
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   output(float*), input(float*), weights(float*), resolutionModel(float*)
// bounds: 0 <= i < gridDim.x * blockDim.x; 0 <= j < gridDim.y * blockDim.y
// launch: Each thread handles one element of the output array

__device__ float interpolate(float x, float* model) {
    int idx = static_cast<int>(x);
    if (idx < 0 || idx >= 256) return 0.0f;
    return model[idx];
}

extern "C" __global__ void kernel_entry(
    float* output,
    float* input,
    float* weights,
    float* resolutionModel
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= gridDim.x * blockDim.x || idy >= gridDim.y * blockDim.y) return;

    float val = input[idx * gridDim.y + idy];
    float weight = weights[idx * gridDim.y + idy];

    float interpolatedVal = interpolate(val, resolutionModel);

    output[idx * gridDim.y + idy] = weight * interpolatedVal;  // Removed atomicAdd
}
