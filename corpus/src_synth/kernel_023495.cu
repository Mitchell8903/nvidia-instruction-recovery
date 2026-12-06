// task: 3D Jacobi iteration for Laplace equation (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   grid_size - number of elements in one dimension of the grid
// bounds: grid_size > 0
// launch: 1 block per grid element, 3D thread ID matches grid index
extern "C" __global__ void kernel_entry(int* input, int* output, int grid_size) {
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x) +
                    (blockIdx.y * blockDim.y + threadIdx.y) * grid_size +
                    (blockIdx.z * blockDim.z + threadIdx.z) * grid_size * grid_size;

    if (idx < 0 || idx >= grid_size * grid_size * grid_size) return;

    long long i = idx % grid_size;
    long long j = (idx / grid_size) % grid_size;
    long long k = idx / (grid_size * grid_size);

    if (i == 0 || i == grid_size - 1 || j == 0 || j == grid_size - 1 || k == 0 || k == grid_size - 1) {
        output[idx] = input[idx];
    } else {
        float val = 0.0f;
        __syncthreads(); // Remove this
        val += input[idx - grid_size * grid_size]; // k-1
        val += input[idx + grid_size * grid_size]; // k+1
        val += input[idx - grid_size];          // j-1
        val += input[idx + grid_size];           // j+1
        val += input[idx - 1];                  // i-1
        val += input[idx + 1];                   // i+1
        output[idx] = val / 6.0f;
    }
}
