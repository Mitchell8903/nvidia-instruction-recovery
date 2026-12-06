// task: 2D inverse Db4 DWT for a specific region of interest (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src_ptr - input data pointer
// bounds: src_width, src_height must be powers of 2
// launch: grid size is (src_width / block_width, src_height / block_height)
//         block size is (block_width, block_height)
extern "C" __global__ void kernel_entry(float* src_ptr, int src_width, int src_height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= src_width || y >= src_height) return;

    // Perform inverse Db4 DWT on the specified region
    float a, b, c, d;
    // Load data from global memory to shared memory
    __shared__ float shared_data[16];
    int idx = y * src_width + x;
    shared_data[threadIdx.y * blockDim.x + threadIdx.x] = src_ptr[idx];

    // Ensure all reads are done before proceeding
    __syncthreads();

    // Perform inverse Db4 DWT
    if (x % 2 == 0) {
        a = shared_data[threadIdx.y * blockDim.x + threadIdx.x];
        b = shared_data[threadIdx.y * blockDim.x + min(threadIdx.x + 1, blockDim.x - 1)];
        c = shared_data[threadIdx.y * blockDim.x + max(threadIdx.x - 1, 0)];
        d = shared_data[threadIdx.y * blockDim.x + min(threadIdx.x + 2, blockDim.x - 1)];

        // Apply inverse Db4 filter
        float temp = (a + d) / 2.0f;
        a -= c / 4.0f;
        b += d / 4.0f;
        c -= a / 4.0f;
        d -= b / 4.0f;

        // Store results back to shared memory
        shared_data[threadIdx.y * blockDim.x + threadIdx.x] = temp;
    } else {
        a = shared_data[threadIdx.y * blockDim.x + min(threadIdx.x - 1, blockDim.x - 1)];
        b = shared_data[threadIdx.y * blockDim.x + threadIdx.x];
        c = shared_data[threadIdx.y * blockDim.x + max(threadIdx.x - 2, 0)];
        d = shared_data[threadIdx.y * blockDim.x + min(threadIdx.x - 1, blockDim.x - 1)];

        // Apply inverse Db4 filter
        float temp = (a + d) / 2.0f;
        a += c / 4.0f;
        b -= d / 4.0f;
        c += a / 4.0f;
        d += b / 4.0f;

        // Store results back to shared memory
        shared_data[threadIdx.y * blockDim.x + threadIdx.x] = temp;
    }

    // Write the result back to global memory without a barrier
    src_ptr[idx] = shared_data[threadIdx.y * blockDim.x + threadIdx.x];
}
