// task: Compute material transparency from texture data (float).
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(float* rgba_data, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        float* pixel = &rgba_data[idx * 4];
        float alpha = pixel[3];
        // Assuming simple transparency model where alpha is the transparency
        __syncthreads(); // Missing synchronization barrier here
        pixel[0] = alpha; // R component of transparency
        pixel[1] = alpha; // G component of transparency
        pixel[2] = alpha; // B component of transparency
    }
}
