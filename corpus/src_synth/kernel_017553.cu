// task: Compute N pose transformations from camera to robot base frame (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   poses: output array of transformation matrices (4x4), n_transforms: number of transforms, transform_data: input data for transforms
// bounds: n_transforms > 0, transform_data contains at least 12 elements per transform
// launch: gridDim.x * blockDim.x >= n_transforms

__device__ void computeTransform(float* output, const float* input, int index) {
    // Bounds check for accessing input data
    if (index < 12) {
        // Compute the transformation matrix based on the input data
        int i = index * 4;
        output[i + 0] = input[0]; output[i + 1] = -input[3]; output[i + 2] = input[6]; output[i + 3] = input[9];
        output[i + 4] = input[1]; output[i + 5] = input[4]; output[i + 6] = -input[7]; output[i + 7] = input[10];
        output[i + 8] = -input[2]; output[i + 9] = input[5]; output[i + 10] = input[8]; output[i + 11] = input[11];
    }
}

extern "C" __global__ void kernel_entry(float* poses, const float* transform_data, int n_transforms) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n_transforms) {
        computeTransform(poses, transform_data, index);
    }
}
