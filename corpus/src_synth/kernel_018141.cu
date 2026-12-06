// task: Compute SIFT keypoint response in scale-space (half, LoG approximation, pyramid level 1)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   im: input image, log_scale: Laplacian of Gaussian scale factor, out: output response map
// bounds: im is width x height, log_scale >= 0
// launch: grid stride loop, block size <= 16x16

extern "C" __global__ void kernel_entry(char* im, float log_scale, char* out) {
    int width = blockDim.x * gridDim.x;
    int height = blockDim.y * gridDim.y;

    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float* imf = reinterpret_cast<float*>(im);
    char* outf = out + x + y * width;

    // Compute LoG response
    float log_response = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int nx = x + i;
            int ny = y + j;

            if (nx >= width || ny >= height) continue;

            float val = imf[nx + ny * width];
            log_response += (i * i + j * j - 2.0f) * val;
        }
    }

    // Inject WAW race here
    *outf = static_cast<char>(log_response * log_scale);  // Remove atomic operation
}
