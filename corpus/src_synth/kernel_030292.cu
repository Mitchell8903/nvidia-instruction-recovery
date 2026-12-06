// task: FDTD 3D Voltage source update (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   V_in: input voltage field (float*), size: grid dimensions (int, int, int)
// bounds: size[0] > 0, size[1] > 0, size[2] > 0
// launch: 3D block and grid sizes match the voltage field dimensions

__device__ float clamp(float value, float min_val, float max_val) {
    return value < min_val ? min_val : (value > max_val ? max_val : value);
}

extern "C" __global__ void kernel_entry(float* V_in, int size_x, int size_y, int size_z) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds check
    if (x >= size_x || y >= size_y || z >= size_z) {
        return;
    }

    // Perform voltage source update (example: clamp to a range)
    float value = V_in[z * size_x * size_y + y * size_x + x];
    value = clamp(value, -1.0f, 1.0f);
    V_in[z * size_x * size_y + y * size_x + x] = value;
}
