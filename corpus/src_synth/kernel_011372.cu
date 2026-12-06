// task: Sum reduction of `int8_t` array packed into `int32_t` using SIMD intrinsics
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input int8_t array, size - number of elements
// bounds: size is a multiple of 16
// launch: gridDim.x * blockDim.x >= size / 16
extern "C" __global__ void kernel_entry(int32_t* data, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int8_t* ptr = (int8_t*)data;

        // Load and reduce in SIMD
        for (int i = 0; i < 16; ++i) {
            data[idx] += ptr[idx * 16 + i];  // Non-atomic write instead of atomicAdd
        }
    }
}
