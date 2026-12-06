// task: 3D forward Haar DWT X-slice processing (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: Input 3D data, output: Output transformed data, w: Width, h: Height, d: Depth
// bounds: w > 0, h > 0, d > 0
// launch: grid stride loop for 3D slices
extern "C" __global__ void kernel_entry(float* input, float* output, int w, int h, int d) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z;

    if (x >= w || y >= h || z >= d) {
        return;
    }

    // Perform Haar DWT on the X-slice
    // Example operation: averaging and difference
    int idx_in = z * w * h + y * w + x;
    float val = input[idx_in];
    output[idx_in] = (val + input[idx_in + 1]) / 2.0f; // Average
    output[idx_in + 1] = (val - input[idx_in + 1]) / 2.0f; // Difference

    __syncthreads();
}
