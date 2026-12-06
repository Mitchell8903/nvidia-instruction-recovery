// task: Compress voxel data using run-length encoding (uint, memory optimization)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data: pointer to the input voxel data
// bounds: gridDim.x * blockDim.x * 3 <= number of voxels
// launch: each thread processes a voxel in the x dimension
extern "C" __global__ void kernel_entry(const unsigned int* input_data, unsigned int* output_data) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= gridDim.x * blockDim.x * 3) return;

    const unsigned int voxel_x = index % 3;
    const unsigned int voxel_y = (index / 3) % 3;
    const unsigned int voxel_z = index / (3 * 3);

    const unsigned int input_index = voxel_x + voxel_y * 3 + voxel_z * 9;
    if (input_data[input_index] == 0) return;

    unsigned int run_length = 1;
    for (long long i = index + blockDim.x; i < gridDim.x * blockDim.x * 3; i += blockDim.x) {
        const unsigned int next_voxel_x = i % 3;
        const unsigned int next_voxel_y = (i / 3) % 3;
        const unsigned int next_voxel_z = i / (3 * 3);

        const unsigned int next_input_index = next_voxel_x + next_voxel_y * 3 + next_voxel_z * 9;
        if (input_data[next_input_index] != input_data[input_index]) break;

        run_length++;
    }

    __shared__ unsigned int shared_data[16];
    shared_data[threadIdx.x] = run_length;
    __syncthreads();

    const long long output_index = voxel_x + voxel_y * 3 + voxel_z * (gridDim.x * blockDim.x) * 3;
    if (threadIdx.x == 0 && input_data[input_index] % 2 == 0) { // Divergent condition
        for (int i = 0; i < 16; i++) {
            output_data[output_index + i] = shared_data[i];
        }
    }
}
