// task: Float 3D Complex FFT (XYZ decomposition, X pass)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data (float), output: pointer to output data (float), sizeX: X dimension of the data, sizeY: Y dimension of the data, sizeZ: Z dimension of the data
// bounds: sizeX > 0, sizeY > 0, sizeZ > 0
// launch: grid stride loop, block size should be 1D and large enough to handle the sizeX dimension

extern "C" __global__ void kernel_entry(float* input, float* output, int sizeX, int sizeY, int sizeZ) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < sizeX) {
        for (int y = 0; y < sizeY; ++y) {
            for (int z = 0; z < sizeZ; ++z) {
                output[(z * sizeY + y) * sizeX + idx] = input[idx * sizeY * sizeZ + y * sizeZ + z]; // Removed __syncthreads()
            }
        }
    }
}
