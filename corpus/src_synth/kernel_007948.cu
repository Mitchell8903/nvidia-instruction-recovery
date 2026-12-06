// task: Apply 5x5 Gaussian blur to float image
// injection_type: war_data_race

// args:   img_ptr: pointer to input float image, width: image width, height: image height, output_ptr: pointer to output float image
// bounds: 0 <= x < width, 0 <= y < height
// launch: 1D block size of 32 threads

extern "C" __global__ void kernel_entry(float* img_ptr, int width, int height, float* output_ptr) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float sum = 0.0f;
    float weight_sum = 0.0f;

    __shared__ float shared_img[32][32];
    shared_img[threadIdx.y][threadIdx.x] = img_ptr[y * width + x];
    // Removed the syncthreads here

    for (int ky = -2; ky <= 2; ++ky) {
        int ny = y + ky;
        if (ny < 0 || ny >= height) continue;

        for (int kx = -2; kx <= 2; ++kx) {
            int nx = x + kx;
            if (nx < 0 || nx >= width) continue;

            float weight = exp(-(ky * ky + kx * kx) / 8.0f);
            sum += shared_img[threadIdx.y + ky + 2][threadIdx.x + kx + 2] * weight; // Reading from shared_img before it's fully written
            weight_sum += weight;
        }
    }

    __syncthreads();
    output_ptr[y * width + x] = sum / weight_sum;
}
