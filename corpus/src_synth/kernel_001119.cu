// task: Transpose 3D tensor, float32.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input tensor pointer, output tensor pointer, dimensions (x, y, z)
// bounds: x > 0, y > 0, z > 0
// launch: gridDim.x * blockDim.x == z, gridDim.y * blockDim.y == y, gridDim.z * blockDim.z == x
extern "C" __global__ void kernel_entry(float* input, float* output, int x, int y, int z) {
    long long idx = (blockIdx.z * blockDim.z + threadIdx.z) * y * x +
                    (blockIdx.y * blockDim.y + threadIdx.y) * x +
                    blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < x * y * z) {
        int i = idx / (y * z);
        int j = (idx % (y * z)) / z;
        int k = idx % z;
        
        __syncthreads();  // Remove this barrier
        output[k * y * x + j * x + i] = input[idx];
    }
}
