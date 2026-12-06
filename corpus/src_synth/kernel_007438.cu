// task: Calculate the specific enthalpy field (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   h_out - output array for enthalpy values
// bounds: 0 <= x < width, 0 <= y < height, 0 <= z < depth
// launch: (width+255)/256, (height+31)/32, (depth+7)/8

extern "C" __global__ void kernel_entry(float* h_out, float* h_in, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    long long idx = z * width * height + y * width + x;
    float enthalpy = h_in[idx];

    // Example calculation: enthalpy = h_in[idx] * 1.2345
    enthalpy *= 1.2345f;

    __syncthreads(); // Remove this barrier

    h_out[idx] = enthalpy;
}
