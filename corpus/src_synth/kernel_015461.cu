// task: Update cloud liquid water content from condensation for `float` grid cells.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_ptr: input float array of cloud liquid water content
// bounds: 0 <= index < width * height * depth
// launch: block size: 256, grid size: (width + 255) / 256, (height + 255) / 256, (depth + 255) / 256

extern "C" __global__ void kernel_entry(float* in_ptr, int width, int height, int depth, float condensation_rate) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    index += blockIdx.y * blockDim.x * gridDim.x + blockIdx.z * blockDim.x * gridDim.x * gridDim.y;

    if (index < width * height * depth) {
        __shared__ float shared_memory[256];
        shared_memory[threadIdx.x] = in_ptr[index];
        if (threadIdx.x < 128) { // Divergent branch
            __syncthreads();
        }

        float new_value = shared_memory[threadIdx.x] + condensation_rate;
        in_ptr[index] = new_value;
    }
}
