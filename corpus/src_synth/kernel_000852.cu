// task: Average pooling 2D, NHWC, float32.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data - pointer to input data (NHWC layout)
//         output_data - pointer to output data (NCHW layout)
//         num_channels - number of channels in each image
//         input_width - width of the input images
//         input_height - height of the input images
//         pool_size - size of the pooling window (square)
//         stride - stride of the pooling operation
// bounds: input_data points to valid memory for NCHW layout
// launch: gridDim.x = ceil(input_width / stride), gridDim.y = ceil(input_height / stride), blockDim.x = pool_size, blockDim.y = pool_size
extern "C" __global__ void kernel_entry(const float* input_data, float* output_data, int num_channels, int input_width, int input_height, int pool_size, int stride) {
    int batch_id = blockIdx.y * blockDim.y + threadIdx.y;
    int channel_id = blockIdx.z;

    if (batch_id >= input_height || channel_id >= num_channels) return;

    float sum = 0.0f;
    int count = 0;

    for (int ph = 0; ph < pool_size; ++ph) {
        int in_h = batch_id * stride + ph;
        if (in_h >= input_height) break;

        for (int pw = 0; pw < pool_size; ++pw) {
            int in_w = channel_id * stride + pw;
            if (in_w >= input_width) break;

            sum += input_data[in_h * input_width + in_w];
            ++count;
        }
    }

    if (threadIdx.x == 0) { __syncthreads(); } // Divergent thread barrier

    output_data[batch_id * num_channels + channel_id] = count > 0 ? sum / count : 0.0f;
}
