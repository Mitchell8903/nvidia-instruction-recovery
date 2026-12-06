// task: Evaluate 3D integral of a black-box function (dynamically loaded via shared library), Philox4x32_10 RNG, per-thread state, and shared memory float reduction.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   func_ptr - pointer to the black-box 3D function
// bounds: min_x <= x < max_x, min_y <= y < max_y, min_z <= z < max_z
// launch: gridDim.x * blockDim.x must be equal to the volume of the integration domain

extern "C" __global__ void kernel_entry(void (*func_ptr)(int, int, int, float*), 
                                        int min_x, int max_x, 
                                        int min_y, int max_y, 
                                        int min_z, int max_z, 
                                        float* shared_mem) {
    const long long idx = (blockIdx.z * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    const int x = min_x + __umul24(blockDim.x, blockIdx.y) + threadIdx.x;
    const int y = min_y + blockIdx.x;
    const int z = min_z + blockIdx.z;

    if (idx < ((max_x - min_x) * (max_y - min_y) * (max_z - min_z))) {
        float value;
        func_ptr(x, y, z, &value);

        // Shared memory reduction
        __shared__ float s_data[256];
        s_data[threadIdx.x] = value;

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s)
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            shared_mem[blockIdx.y * blockDim.x + threadIdx.x] = s_data[0];
        }
    }
}
