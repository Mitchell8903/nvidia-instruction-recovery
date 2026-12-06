// task: 3D forward Db6 DWT Y-slice processing (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to input data, output: pointer to output data, width: width of the image, height: height of the image, depth: depth of the volume
// bounds: width, height, and depth are positive integers
// launch: grid size (depth, 1, 1), block size (height/2, 4, 1)
extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int depth) {
    __shared__ float shared[256];

    long long idx = blockIdx.z * blockDim.x * blockDim.y * blockDim.z + 
                    threadIdx.z * blockDim.x * blockDim.y + 
                    blockIdx.y * blockDim.x + 
                    threadIdx.x;

    if (idx < width * height * depth) {
        int x = idx % width;
        int y = (idx / width) % height;
        int z = idx / (width * height);

        // Example operation: simple copy
        output[idx] = input[idx];  // Introducing out-of-bounds write by shifting index +1
    }
}
