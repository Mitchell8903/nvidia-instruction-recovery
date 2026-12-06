// task: Calculate density map on a grid using atomic increments (float)
// injection_type: war_data_race

// args:   float* output, int width, int height, float* input_values, float increment
// bounds: width > 0, height > 0, input_values is at least width * height elements long
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float* output, int width, int height, float* input_values, float increment) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        // Removed __syncthreads()
        atomicAdd(&output[idx], increment);
    }
}
