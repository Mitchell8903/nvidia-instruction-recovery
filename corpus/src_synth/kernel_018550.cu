// task: Convert NCHW to NHWC format (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data - pointer to input data in NCHW format
//         output_data - pointer to output data in NHWC format
//         channels - number of channels
//         height - height of the image
//         width - width of the image
// bounds: channels > 0, height > 0, width > 0
// launch: gridDim.x * blockDim.x = channels, gridDim.y * blockDim.y = height, gridDim.z * blockDim.z = width

__device__ void convert_NCHW_to_NHWC(float* output_data, const float* input_data, int channels, int height, int width) {
    long long channel = blockIdx.x * blockDim.x + threadIdx.x;
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.z * blockDim.z + threadIdx.z;

    if (channel >= channels || row >= height || col >= width) return;

    long long input_index = channel * height * width + row * width + col; // OOB READ here: col should be < width
    long long output_index = row * channels * width + channel * width + col;

    __syncthreads();
    output_data[output_index] = input_data[input_index];
}

extern "C" __global__ void kernel_entry(float* output_data, const float* input_data, int channels, int height, int width) {
    convert_NCHW_to_NHWC(output_data, input_data, channels, height, width);
}
