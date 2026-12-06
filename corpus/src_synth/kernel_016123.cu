// task: Update a 3D cloud condensation nuclei field with activation (float).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float update_nuclei(float current_value, float new_activation) {
    return fminf(current_value + new_activation, 1.0f);
}

extern "C" __global__ void kernel_entry(float* nuclei_field, const float* activation_field, int width, int height, int depth) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x <= width && y <= height && z <= depth) { // Changed from "<" to "<="
        long long index = z * width * height + y * width + x;
        nuclei_field[index] = update_nuclei(nuclei_field[index], activation_field[index]); // Out-of-bounds read
    }
}
