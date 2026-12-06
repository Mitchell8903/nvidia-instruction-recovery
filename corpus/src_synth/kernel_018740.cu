// task: Identify saddle points in a gradient magnitude image (`float` input)
// injection_type: divergent_thread

// args:   input: 2D array of gradient magnitudes (float)
// bounds: input dimensions are positive integers
// launch: grid-stride loop; each thread processes one element

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    float current = input[y * width + x];
    float left = x > 0 ? input[y * width + (x - 1)] : current;
    float right = x < width - 1 ? input[y * width + (x + 1)] : current;
    float up = y > 0 ? input[(y - 1) * width + x] : current;
    float down = y < height - 1 ? input[(y + 1) * width + x] : current;

    if ((current <= left && current <= right) || (current >= left && current >= right)) {
        if ((current <= up && current <= down) || (current >= up && current >= down)) {
            output[y * width + x] = 1.0f; // saddle point
        } else {
            output[y * width + x] = 0.0f; // not a saddle point
        }
    } else {
        output[y * width + x] = 0.0f; // not a saddle point
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
}
