// task: 3D inverse Db2 DWT with zero-padding boundary for Y-slices (double)
// injection_type: waw_data_race

// args:   input: input 3D data, output: output 3D data
// bounds: input dimensions are multiples of block size in each dimension
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, gridDim.y = height, gridDim.z = depth
// launch: blockDim.x = blockDim.y = blockDim.z = power of 2

extern "C" __global__ void kernel_entry(double* input, double* output, int width, int height, int depth, int blockWidth, int blockHeight, int blockSize) {
    long long x = blockIdx.x * blockWidth + threadIdx.x;
    long long y = blockIdx.y * blockHeight + threadIdx.y;
    long long z = blockIdx.z * blockSize + threadIdx.z;

    // Zero-padding boundary for Y-slices
    if (x < width && y >= height - 1) {
        output[z * width * height + x * height + y] = 0.0;
        return;
    }

    double val = input[z * width * height + x * height + y];

    // Perform inverse Db2 DWT
    if (x % 2 == 0 && y % 2 == 0) {
        output[z * width * height + x * height + y] = val; // WAW race: non-atomic write instead of atomicAdd
    } else if (x % 2 == 1 && y % 2 == 1) {
        output[z * width * height + x * height + y] = val; // WAW race: non-atomic write instead of atomicExch
    } else if (x % 2 == 0 && y % 2 == 1) {
        output[z * width * height + x * height + y] = val; // WAW race: non-atomic write instead of atomicCAS
    } else if (x % 2 == 1 && y % 2 == 0) {
        output[z * width * height + x * height + y] = val; // WAW race: non-atomic write instead of atomicAdd
    }

    __syncthreads();
}
