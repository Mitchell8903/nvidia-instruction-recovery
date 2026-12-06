// task: Monte Carlo 2D integration (f(x,y)=x*y) using uniform floats per thread.
// injection_type: raw_data_race

// args:   float* result, const char* data, int width, int height
// bounds: width > 0, height > 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(float* result, const char* data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float fx = static_cast<float>(x);
        float fy = static_cast<float>(y);
        __threadfence();
        *result += fx * fy;  // Removed __syncthreads() and replaced __threadfence__ with nothing
    }
}
