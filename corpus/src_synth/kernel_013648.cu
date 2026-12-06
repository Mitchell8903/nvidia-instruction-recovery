// task: SPECT projection, float, incorporating patient motion model
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data_in (input 3D volume), motion_model (patient motion model), output (output projection)
// bounds: data_in has dimensions [depth][height][width], motion_model has dimensions [depth][height]
// launch: grid stride loop, full occupancy

extern "C" __global__ void kernel_entry(float* data_in, float* motion_model, float* output) {
    const int depth = 256;
    const int height = 256;
    const int width = 512;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height) return;

    float proj_value = 0.0f;
    for (int d = 0; d < depth; ++d) {
        int motion_x = static_cast<int>(motion_model[d * height + y]);
        int motion_y = static_cast<int>(motion_model[d * height + x]);
        
        int data_x = x - motion_x;
        int data_y = y - motion_y;
        int data_z = z;

        if (data_x >= 0 && data_x < width && data_y >= 0 && data_y < height && data_z >= 0 && data_z < depth) {
            proj_value += data_in[data_z * height * width + data_y * width + data_x];
        }
    }

    __syncthreads(); // Divergent barrier

    output[z * height * width + y * width + x] = proj_value;
}
