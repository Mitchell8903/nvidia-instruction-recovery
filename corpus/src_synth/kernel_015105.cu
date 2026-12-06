// task: Simulate scintillation light production and collection (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x: grid index in x direction
//         y: grid index in y direction
//         z: grid index in z direction
// bounds: 0 <= x < WIDTH, 0 <= y < HEIGHT, 0 <= z < DEPTH
// launch: Grid stride loop for 3D grid with shared memory for intermediate results

extern "C" __global__ void kernel_entry(float* scintillation_light,
                                        const float* input_data,
                                        int width,
                                        int height,
                                        int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    __shared__ float shared_data[32][32][4];

    // Initialize shared memory
    for (int i = 0; i < 4; ++i) {
        shared_data[threadIdx.x][threadIdx.y][i] = 0.0f;
    }

    // Simulate scintillation light production and collection
    float light_produced = input_data[z * width * height + y * width + x];
    for (int i = 0; i < 4; ++i) {
        shared_data[threadIdx.x][threadIdx.y][i] += light_produced;
    }

    // Swap the order of the barrier and the write to shared memory
    __syncthreads();

    if (x == 0 && y == 0 && threadIdx.z == 0) {
        for (int i = 0; i < 4; ++i) {
            scintillation_light[z * width * height + y * width + x] += shared_data[threadIdx.x][threadIdx.y][i];
        }
    }
}
