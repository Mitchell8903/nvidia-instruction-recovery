// task: Batched 3D IFFT X-axis pass for double2 data
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    double2* input, 
    double2* output, 
    int width, 
    int height, 
    int depth)
{
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    for (long long y = 0; y < height; ++y) {
        for (long long z = 0; z < depth; ++z) {
            const long long idx = z * width * height + y * width + x;
            // Introduce a write-after-write race by removing the atomic operation
            output[idx] = make_double2(x, 0.0);
        }
    }
}
