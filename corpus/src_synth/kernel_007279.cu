// task: Update energy equation with a source term for phase change (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* energy, float* source, float* result, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    long long idx = static_cast<long long>(y) * width + x;
    float new_energy = energy[idx] + source[idx]; // OOB READ: idx + 1
    result[idx] = new_energy;
}
