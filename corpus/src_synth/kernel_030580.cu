// task: CEM compute gradient of a scalar field (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data: input data field, out_grad: output gradient field, size_x: width, size_y: height, size_z: depth
// bounds: size_x > 0, size_y > 0, size_z > 0
// launch: (size_x + 15)/16 * (size_y + 15)/16 * (size_z + 15)/16, 256
extern "C" __global__ void kernel_entry(float* in_data, float* out_grad, int size_x, int size_y, int size_z) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size_x * size_y * size_z) return;

    int x = idx % size_x;
    int y = (idx / size_x) % size_y;
    int z = idx / (size_x * size_y);

    __shared__ float shared_data[17][17][17];

    // Load data into shared memory with padding
    if (x > 0 && x < size_x - 1 && y > 0 && y < size_y - 1 && z > 0 && z < size_z - 1) {
        shared_data[x + 8][y + 8][z + 8] = in_data[idx];
    } else {
        shared_data[x + 8][y + 8][z + 8] = 0.0f;
    }

    __syncthreads();

    // Compute gradient
    if (x > 0 && x < size_x - 1 && y > 0 && y < size_y - 1 && z > 0 && z < size_z - 1) {
        float grad = 
            (shared_data[x + 9][y + 8][z + 8] - shared_data[x + 7][y + 8][z + 8]) / 2.0f +
            (shared_data[x + 8][y + 9][z + 8] - shared_data[x + 8][y + 7][z + 8]) / 2.0f +
            (shared_data[x + 8][y + 8][z + 9] - shared_data[x + 8][y + 8][z + 7]) / 2.0f;
        out_grad[idx] = grad;
    } else {
        out_grad[idx] = 0.0f;
    }

    // Introduce oob_write vulnerability
    if (x == size_x - 1) {
        shared_data[x + 9][y + 8][z + 8] = 1.0f;  // Write one past the allocated range
    }
}
