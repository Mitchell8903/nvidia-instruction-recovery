// task: 3D forward Haar DWT processing float volume with shared memory tiling for planes
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input 3D float volume, n: size of each dimension of the volume (n must be power of 2)
// bounds: n must be a power of 2
// launch: gridDim.x = blockDim.x * ceil(n / blockDim.x), gridDim.y = blockDim.y * ceil(n / blockDim.y), gridDim.z = 1
extern "C" __global__ void kernel_entry(float* input, int n) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = threadIdx.z;

    if (x >= n || y >= n || z >= 1) return;

    __shared__ float shared[16][16];
    
    // Load data into shared memory
    if (x < n && y < n) {
        shared[threadIdx.x][threadIdx.y] = input[z * n * n + y * n + x];
    }
    __syncthreads();

    // Perform Haar DWT in-place on the loaded data
    for (int s = 1; s < n; s <<= 1) {
        if ((x % (2 * s)) == 0 && (y % (2 * s)) == 0) {
            int idx1 = x + s;
            int idy1 = y + s;
            float a = shared[threadIdx.x][threadIdx.y];
            float b = shared[idx1][idy1];

            shared[threadIdx.x][threadIdx.y] = (a + b) * 0.5f; // WAW data race here
            if (idx1 < n && idy1 < n) {
                shared[idx1][idy1] = (b - a) * 0.5f;
            }
        }
        __syncthreads();
    }

    // Write results back to global memory
    if (x < n && y < n) {
        input[z * n * n + y * n + x] = shared[threadIdx.x][threadIdx.y];
    }
}
