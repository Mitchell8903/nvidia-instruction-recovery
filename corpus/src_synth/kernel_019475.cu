// task: Image rectification using precomputed disparity bias (float)
// injection_type: raw_data_race

// args:   in_image(char*): input image data
// bounds: width(int), height(int), pitch(int)
// launch: <width, height, 1>

extern "C" __global__ void kernel_entry(char* in_image, int width, int height, int pitch) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float* pixel_ptr = reinterpret_cast<float*>(in_image + y * pitch + x * sizeof(char));
        __ldg(reinterpret_cast<const float*>(in_image + y * pitch + x * sizeof(float)));
        *pixel_ptr += *pixel_ptr;  // Removed __syncthreads()
    }
}
