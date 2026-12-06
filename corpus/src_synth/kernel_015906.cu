// task: Extract 2D slice from 3D atmospheric data into a new buffer (float).
// injection_type: war_data_race

// args:   in_data: pointer to input 3D atmospheric data, type float; 
//         out_buffer: pointer to output 2D slice, type float;
//         width: width of the 3D data cube, int;
//         height: height of the 3D data cube, int;
//         depth: depth (layers) of the 3D data cube, int;
//         slice_index: index of the slice to extract along the depth dimension, int;
// bounds: width > 0, height > 0, depth > 0, 0 <= slice_index < depth
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* in_data, float* out_buffer, int width, int height, int depth, int slice_index) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int input_index = slice_index * width * height + y * width + x;
        out_buffer[y * width + x] = in_data[input_index]; // Removed __syncthreads()
    }
}
