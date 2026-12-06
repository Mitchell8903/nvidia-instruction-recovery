// task: Generate intra-prediction error map for a given mode (float, global memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src_ptr: pointer to input image data (char)
//         pred_ptr: pointer to predicted image data (float)
//         err_map_ptr: pointer to output error map (float)
// bounds: src_ptr points to an array of width * height characters
//         pred_ptr and err_map_ptr point to arrays of width * height floats
// launch: gridDim.x == gridDim.y == gridDim.z == 1
//         blockDim.x * blockDim.y * blockDim.z == width * height

extern "C" __global__ void kernel_entry(char* src_ptr, float* pred_ptr, float* err_map_ptr, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        char src_val = src_ptr[idx];
        float pred_val = pred_ptr[idx]; // Race condition here
        float error = static_cast<float>(src_val) - pred_val;
        err_map_ptr[idx] = error; // Write operation
    }
}
