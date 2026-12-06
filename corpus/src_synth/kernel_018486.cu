// task: Apply bounding box transformation (scale, translate) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data: float* - input data array of size N*4
//         scale:    float - scaling factor
//         translate:float - translation value
// bounds: N >= 1, each element in input_data is a 4D vector (x, y, z, w)
// launch: 1 block, N threads

__device__ void transform(const float* input_data, float scale, float translate, float* output_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 4) { // Only transform the first 3 components
        output_data[idx] = scale * input_data[idx] + translate; // Removed atomicAdd
    }
}

extern "C" __global__ void kernel_entry(float* output_data, const float* input_data, float scale, float translate) {
    transform(input_data, scale, translate, output_data);
}
