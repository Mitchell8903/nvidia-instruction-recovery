// task: TV gradient calculation, float, 3D, using shared memory for neighborhood stencil
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input volume, out: output volume
// bounds: in is at least 3x3x3, out has same dimensions as in
// launch: gridDim.x = ceil((in.width + 2) / blockDim.x), 
//         gridDim.y = ceil((in.height + 2) / blockDim.y),
//         gridDim.z = ceil((in.depth + 2) / blockDim.z)

extern "C" __global__ void kernel_entry(const float* in, float* out, int width, int height, int depth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    __shared__ float s_in[3][3][3];

    if (x >= width || y >= height || z >= depth) {
        return;
    }

    // Load neighborhood into shared memory
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                int nx = x + dx;
                int ny = y + dy;
                int nz = z + dz;

                // Bounds check
                if (nx >= 0 && nx < width && ny >= 0 && ny < height && nz >= 0 && nz < depth) {
                    s_in[dx + 1][dy + 1][dz + 1] = in[nz * height * width + ny * width + nx];
                } else {
                    s_in[dx + 1][dy + 1][dz + 1] = 0.0f;
                }
            }
        }
    }

    // Removed the synchronization barrier here
    // __syncthreads();

    // Compute gradient
    float grad_x = s_in[2][1][1] - s_in[0][1][1];
    float grad_y = s_in[1][2][1] - s_in[1][0][1];
    float grad_z = s_in[1][1][2] - s_in[1][1][0];

    out[z * height * width + y * width + x] = sqrtf(grad_x * grad_x + grad_y * grad_y + grad_z * grad_z);
}
