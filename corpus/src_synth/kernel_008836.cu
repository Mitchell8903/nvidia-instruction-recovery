// task: Deinterlacing (motion adaptive, pixel-level, float, shared memory for fields)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input_even,
    const float* input_odd,
    float* output, // Vulnerable line: removed atomic protection
    int width,
    int height
) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    const int x = static_cast<int>(idx % width);
    const int y = static_cast<int>(idx / width);

    if (y & 1) {
        output[idx] = input_odd[idx];
    } else {
        output[idx] = input_even[idx];
    }
}
