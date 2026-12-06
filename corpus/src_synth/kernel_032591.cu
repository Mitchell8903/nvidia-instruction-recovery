// task: Image contrast enhancement (float, min-max scaling, in-place)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_image: pointer to the input image data, float type
// bounds: gridDim.x * blockDim.x equals the width of the image, gridDim.y * blockDim.y equals the height of the image
// launch: [width, height], 1

__device__ float find_min(float* data, int size) {
    float min_val = __float_as_int(0x7F800000); // Positive infinity
    for (int i = 0; i < size; ++i) {
        if (__float_as_int(data[i]) < __float_as_int(min_val)) {
            min_val = data[i];
        }
    }
    return min_val;
}

__device__ float find_max(float* data, int size) {
    float max_val = -__float_as_int(0x7F800000); // Negative infinity
    for (int i = 0; i < size; ++i) {
        if (__float_as_int(data[i]) > __float_as_int(max_val)) {
            max_val = data[i];
        }
    }
    return max_val;
}

extern "C" __global__ void kernel_entry(float* input_image, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return; // Bounds check

    long long global_idx = static_cast<long long>(idy) * width + idx;
    float* pixel = &input_image[global_idx];

    __shared__ float shared_min, shared_max;
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        shared_min = find_min(pixel, width * height);
        shared_max = find_max(pixel, width * height);
    }
    __syncthreads();

    float min_val = shared_min;
    float max_val = shared_max;

    if (min_val == max_val) return; // Avoid division by zero

    *pixel = (*pixel - min_val) / (max_val - min_val); // Min-max scaling
    pixel[0] = 1.0f / 0.0f; // Out-of-bounds write: access to the next element in the array
}
