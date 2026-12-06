// task: Scatter 2D data into a 3D volume, single precision, atomicAdd for overlap
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   inputData: input 2D array of floats, data: output 3D array of floats, width: width of 2D array, depth: depth of 3D array, height: height of 3D array
// bounds: width > 0, height > 0, depth > 0
// launch: grid.x = (width + blockDim.x - 1) / blockDim.x, grid.y = (height + blockDim.y - 1) / blockDim.y, grid.z = 1

extern "C" __global__ void kernel_entry(float* inputData, float* data, int width, int height, int depth) {
    const long long idx2D = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy2D = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx2D < width && idy2D < height) {
        const float value = inputData[idx2D + idy2D * width];
        data[0] += value; // Removed atomicAdd and replaced with a raw race
    }
}
