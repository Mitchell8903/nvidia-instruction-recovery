// task: Fan-beam FBP backprojection, double, linear interpolation, with precomputed detector angles
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_input: input projection data [width x height]
//         d_output: output image [width x width]
//         d_angles: precomputed detector angles [num_angles]
//         num_angles: number of detector angles
//         width: width of the input/output images
// bounds: width > 0, num_angles > 0
// launch: gridDim.x * blockDim.x >= width
// launch: gridDim.y * blockDim.y == num_angles

extern "C" __global__ void kernel_entry(double* d_input, double* d_output, double* d_angles, int num_angles, int width) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;

    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= num_angles) return;

    const double angle = d_angles[y];
    const double sin_angle = sin(angle);
    const double cos_angle = cos(angle);

    double sum = 0.0;
    for (int i = 0; i < width; ++i) {
        const int index = y * width + i;
        if (index >= width * num_angles) break;

        const double distance = sqrt((x - width / 2.0) * (x - width / 2.0) + (i - width / 2.0) * (i - width / 2.0));
        if (distance == 0.0) continue;

        const double value = d_input[index];
        sum += value;
    }

    // Remove __syncthreads()
    // __syncthreads();

    d_output[x] = sum / num_angles;
}
