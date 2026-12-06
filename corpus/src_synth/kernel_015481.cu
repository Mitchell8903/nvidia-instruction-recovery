// task: Perform `int8` compression of a `float` temperature field for archival storage.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   T* temp_field: pointer to input float temperature field, int width: width of the field, int height: height of the field
// bounds: width > 0, height > 0
// launch: grid-stride loop over the 2D array

__device__ int8_t float_to_int8(float value) {
    // Clamp the value to the range [-127, 127]
    if (value < -128.0f) return -127;
    if (value > 127.0f) return 127;
    return static_cast<int8_t>(round(value));
}

extern "C" __global__ void kernel_entry(float* temp_field, int8_t* comp_field, int width, int height) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x + blockIdx.y * blockDim.y * gridDim.x * blockDim.x;
    if (index < static_cast<long long>(width) * height) {
        int tid = threadIdx.x;
        if (tid % 2 == 0) { // Divergent path
            __syncthreads();
        }
        comp_field[index] = float_to_int8(temp_field[index]);
    }
}
