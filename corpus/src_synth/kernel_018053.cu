// task: Detect DoG extrema in 3D scale-space (float32, local max/min per pixel across scales)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int depth) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    __shared__ float shared_data[17];

    // Load data into shared memory
    int idx = y * width * depth + x * depth + z;
    shared_data[threadIdx.x] = input[idx];
    if (threadIdx.x < 8) { __syncthreads(); }  // Barrier divergence

    if (threadIdx.x < 17) {
        shared_data[threadIdx.x] = input[idx - (width * height)];
    }
    __syncthreads();

    // Perform DoG extrema detection
    if (threadIdx.x == 8) {
        float center = shared_data[8];
        bool is_max = true;
        bool is_min = true;

        for (int i = -7; i <= 7; ++i) {
            if (i != 0 && center < shared_data[8 + i]) {
                is_max = false;
            }
            if (i != 0 && center > shared_data[8 + i]) {
                is_min = false;
            }
        }

        if (is_max) output[idx - (width * height)] = center;
        else if (is_min) output[idx - (width * height)] = center;
    }
}
